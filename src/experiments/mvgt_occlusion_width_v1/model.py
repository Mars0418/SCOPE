"""Frozen W7 architecture with crossed width and nonlearned soft-occlusion prior."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from cvgte.model import camera_project, sample_maps as sample_depth
from cvgte.model_xyz_geometry import sample_maps

def masked_softmax(logits, mask, dim):
    weights=torch.softmax(logits.masked_fill(~mask,-1e4),dim=dim)*mask
    return weights/weights.sum(dim,keepdim=True).clamp_min(1e-12)

@torch.no_grad()
def occlusion_log_prior(cache,uv,z):
    """Unknown depth is neutral; positive camera depth is not proof of visibility."""
    depth=cache['depth_m'].float()
    observed=sample_depth(depth.unsqueeze(2),uv).squeeze(-1)
    b,v,h,w=cache['depth_valid'].shape
    quality=F.grid_sample(cache['depth_valid'].float().reshape(b*v,1,h,w),
        (2*uv-1).reshape(b*v,1,-1,2),mode='nearest',align_corners=False).reshape(b,v,-1)
    known=torch.isfinite(observed)&(observed>0)&(quality>.5)&torch.isfinite(z)
    delta=(observed-z)/cache['scene_scale_m'].float()[:,None,None].clamp_min(1e-8)
    delta=torch.where(known,delta,torch.zeros_like(delta))
    # log(sigmoid) is stable even for points far behind an observed surface.
    return torch.where(known,F.logsigmoid((delta+.05)/.15),torch.zeros_like(delta))


class OcclusionViewScorer(nn.Module):
    def __init__(self, semantic_dim=1152, dimension=128, heads=4, gate_gamma=10., occlusion=False):
        super().__init__()
        if dimension%heads:raise ValueError("dimension/heads mismatch")
        self.dimension,self.heads,self.gate_gamma=dimension,heads,gate_gamma
        self.occlusion=bool(occlusion)
        self.semantic_projection=nn.Conv2d(semantic_dim,dimension,1)
        self.head_meta=nn.Sequential(nn.Linear(10,dimension),nn.GELU(),nn.Linear(dimension,dimension))
        self.head_norm=nn.LayerNorm(dimension)
        self.missing_head=nn.Parameter(torch.zeros(dimension))
        self.head_score=nn.Linear(dimension,1)
        self.head_context=nn.Linear(dimension,dimension)
        self.view_geometry=nn.Sequential(nn.Linear(8,dimension),nn.GELU(),nn.Linear(dimension,dimension))
        self.view_norm=nn.LayerNorm(dimension)
        self.candidate_geometry=nn.Sequential(nn.Linear(9,dimension),nn.GELU(),nn.Linear(dimension,dimension))
        self.query_norm=nn.LayerNorm(dimension)
        self.q=nn.Linear(dimension,dimension);self.k=nn.Linear(dimension,dimension);self.v=nn.Linear(dimension,dimension)
        self.attention_output=nn.Linear(dimension,dimension)
        self.fused_norm=nn.LayerNorm(dimension)
        self.point_head=nn.Sequential(nn.Linear(dimension,dimension),nn.GELU(),nn.Linear(dimension,1))
        self.inout_head=nn.Sequential(nn.Linear(2*dimension+1,128),nn.GELU(),nn.Linear(128,1))
    def forward(self,cache):
        # Depth is read only for the explicitly enabled attention prior.
        points=cache["query_xyz_m"].float();mask=cache["query_mask"].bool()
        if not mask.any(-1).all():raise ValueError("empty candidates require abstention")
        sem=cache["semantic"].float();B,V,C,H,W=sem.shape;N=points.shape[1];D=self.dimension
        maps=self.semantic_projection(sem.reshape(B*V,C,H,W)).reshape(B,V,D,H,W)
        uv,z,valid=camera_project(points,cache["K"],cache["RT"],cache["image_hw"])
        uv=torch.nan_to_num(uv,nan=-10.,posinf=10.,neginf=-10.)
        valid=valid&mask[:,None,:]
        features=sample_maps(maps,uv)
        valid=valid&torch.isfinite(features).all(-1)
        features=torch.nan_to_num(features)*valid[...,None]
        hv=cache["head_valid"].bool()
        hpatch=sample_maps(maps,cache["head_uv"].float())
        hpv=cache["head_point_valid"].bool()
        hpatch=torch.nan_to_num(hpatch)
        h=(hpatch*hpv[...,None]).sum(2)/hpv.sum(2).clamp_min(1)[...,None]
        h=self.head_norm(h+self.head_meta(cache["head_metadata"].float()))
        h=torch.where(hv[...,None],h,self.missing_head[None,None,:])
        beta=masked_softmax(self.head_score(h).squeeze(-1),hv,dim=1)
        person=(h*beta[...,None]).sum(1)
        person=torch.where(hv.any(1)[:,None],person,self.missing_head[None,:])
        frame=cache["local_frame"].float();eye=cache["eye_xyz"].float()
        scale=cache["scene_scale_m"].float().clamp_min(1e-8)
        rel=torch.einsum("bnj,bjk->bnk",points-eye[:,None,:],frame)/scale[:,None,None]
        radius=torch.linalg.vector_norm(rel,dim=-1).clamp_min(1e-8)
        direction=rel/radius[...,None]
        angles=torch.stack([torch.atan2(rel[...,0],rel[...,2]),torch.atan2(rel[...,1],rel[...,2])],-1)
        geom=torch.cat([rel,direction,torch.log1p(radius)[...,None],angles],-1)
        query=self.query_norm(self.candidate_geometry(geom)+person[:,None,:])
        RT=cache["RT"].float();centers=-torch.einsum("bvji,bvj->bvi",RT[...,:3],RT[...,3])
        observation=F.normalize(points[:,None,:,:]-centers[:,:,None,:],dim=-1,eps=1e-8)
        observation=torch.einsum("bvnj,bjk->bvnk",observation,frame)
        cam_forward=torch.einsum("bvj,bjk->bvk",RT[:,:,2,:3],frame)[:,:,None,:].expand(-1,-1,N,-1)
        view_geo=torch.cat([uv,observation,cam_forward],-1)
        tokens=self.view_norm(features+self.view_geometry(view_geo)+self.head_context(h)[:,:,None,:])
        # N independent small attention operations over views, not NxN attention.
        dh=D//self.heads
        Q=self.q(query).reshape(B,N,self.heads,dh)
        K=self.k(tokens).reshape(B,V,N,self.heads,dh).permute(0,2,3,1,4)
        value=self.v(tokens).reshape(B,V,N,self.heads,dh).permute(0,2,3,1,4)
        logits=(Q[:,:,:,None,:]*K).sum(-1)/math.sqrt(dh)
        amask=valid.permute(0,2,1)[:,:,None,:].expand(-1,-1,self.heads,-1)
        if self.occlusion:
            prior=occlusion_log_prior(cache,uv,z)
            logits=logits+prior.permute(0,2,1)[:,:,None,:]
        weights=masked_softmax(logits,amask,-1)
        fused=(weights[...,None]*value).sum(-2).reshape(B,N,D)
        fused=self.fused_norm(query+self.attention_output(fused))
        score=self.point_head(fused).squeeze(-1)
        supported=valid.any(1)
        if not supported.any(-1).all():raise ValueError("no RGB projection support; abstain")
        score=score.masked_fill(~supported,-1e8)
        logp=torch.log_softmax(score,-1);p=logp.exp()*supported
        gaze=(p[...,None]*points).sum(1)
        out_uv,out_z,_=camera_project(gaze[:,None],cache["K"],cache["RT"],cache["image_hw"])
        out_uv,out_z=out_uv.squeeze(2),out_z.squeeze(2)
        gate=(torch.sigmoid(self.gate_gamma*out_uv)*torch.sigmoid(self.gate_gamma*(1-out_uv))).prod(-1)
        # Camera-front check only, not a sensed-depth/occlusion prior.
        gate=gate*torch.sigmoid(self.gate_gamma*out_z/scale[:,None])
        mass=(p[:,None,:]*valid).sum(-1)
        scene_summary=(tokens*p[:,None,:,None]*valid[...,None]).sum(2)
        learned=self.inout_head(torch.cat([scene_summary,h,mass[...,None]],-1)).squeeze(-1).sigmoid()
        return dict(probabilities=p,log_probabilities=logp,valid=valid,uv=uv,
            gaze_xyz_m=gaze,reprojected_uv=out_uv,learned_inout_probability=learned,
            inout_probability=learned*gate,view_attention=weights.mean(2).permute(0,2,1),
            head_attention=beta)
