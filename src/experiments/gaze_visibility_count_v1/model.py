"""Gaze-to-scene attention and point-specific reverse gating, fixed real coordinates."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from cvgte.model import camera_project
from cvgte.model_xyz_geometry import sample_maps
from cvgte.model_w7_person_view import PersonViewScorer,masked_softmax


def soft_cone(directions,current):
    """Our circular Gaussian angular prior; NOT a Gaze-LLE paper formula."""
    current=current[:,None,:].expand_as(directions)
    cosine=(directions*current).sum(-1).clamp(-1,1)
    sine=torch.linalg.vector_norm(torch.cross(directions,current,dim=-1),dim=-1)
    theta=torch.atan2(sine,cosine)
    return .02+.98*torch.exp(-.5*(theta/math.radians(15.))**2)


def absolute_fusion(query,visual,visibility,weights,norm,enabled=True):
    # Each head's visibility expectation retains absolute evidence strength.
    # Gate the residual, not the entire token before LayerNorm.
    confidence=(weights*visibility.permute(0,2,1)[:,:,None,:]).sum(-1).mean(-1)
    residual=visual*(confidence[...,None] if enabled else 1.)
    return norm(query+residual),confidence,residual


class InteractionBlock(nn.Module):
    def __init__(self,dimension=128,heads=4,cone=False):
        super().__init__();self.heads=heads;self.dimension=dimension;self.cone=cone
        self.q=nn.Linear(dimension,dimension);self.k=nn.Linear(dimension,dimension)
        self.v=nn.Linear(dimension,dimension);self.output=nn.Linear(dimension,dimension)
        self.query_norm=nn.LayerNorm(dimension)
        self.feedforward=nn.Sequential(nn.Linear(dimension,2*dimension),nn.GELU(),nn.Linear(2*dimension,dimension))
        self.ff_norm=nn.LayerNorm(dimension)
        self.reverse_gate=nn.Linear(2*dimension+9,dimension)
        self.reverse_value=nn.Sequential(nn.Linear(2*dimension+9,dimension),nn.GELU(),nn.Linear(dimension,dimension))
        self.reverse_scale=nn.Parameter(torch.tensor(.1))
        self.angular_strength=nn.Parameter(torch.tensor(0.))

    def forward(self,q,points,geometry,directions,current,mask):
        B,N,D=points.shape;dh=D//self.heads
        query=self.q(q).reshape(B,self.heads,dh)
        key=self.k(points).reshape(B,N,self.heads,dh).transpose(1,2)
        value=self.v(points).reshape(B,N,self.heads,dh).transpose(1,2)
        score=(query[:,:,None,:]*key).sum(-1)/math.sqrt(dh)
        if self.cone:
            score=score+F.softplus(self.angular_strength)*soft_cone(directions,current)[:,None,:].log()
        else:
            angle_cost=1-(directions*current[:,None,:]).sum(-1).clamp(-1,1)
            score=score-F.softplus(self.angular_strength)*angle_cost[:,None,:]
        weights=masked_softmax(score,mask[:,None,:].expand(-1,self.heads,-1),-1)
        update=(weights[...,None]*value).sum(-2).reshape(B,D)
        q=self.query_norm(q+self.output(update));q=self.ff_norm(q+self.feedforward(q))
        context=torch.cat([points,q[:,None,:].expand(-1,N,-1),geometry],-1)
        update=torch.sigmoid(self.reverse_gate(context))*self.reverse_value(context)
        points=points+self.reverse_scale*update*mask[...,None]
        return q,points,weights.mean(1)


class InteractionScorer(PersonViewScorer):
    def __init__(self,rounds=2,occlusion=True,semantic_dim=1152,dimension=128,heads=4,gate_gamma=10.,absolute=True,cone=False):
        super().__init__(semantic_dim,dimension,heads,gate_gamma)
        self.rounds=rounds;self.occlusion=occlusion;self.absolute=absolute;self.cone=cone
        self.direction_embedding=nn.Sequential(nn.Linear(3,dimension),nn.GELU(),nn.Linear(dimension,dimension))
        self.gaze_norm=nn.LayerNorm(dimension)
        self.blocks=nn.ModuleList([InteractionBlock(dimension,heads,cone) for _ in range(2)])
        self.direction_head=nn.Linear(dimension,3)
        nn.init.zeros_(self.direction_head.weight);nn.init.zeros_(self.direction_head.bias)

    def forward(self,cache):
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
        visibility=torch.ones_like(z)
        if self.occlusion:
            surface=sample_maps(cache['depth_m'].float()[:,:,None],uv).squeeze(-1)
            b,v,hh,ww=cache['depth_valid'].shape
            quality=F.grid_sample(cache['depth_valid'].float().reshape(b*v,1,hh,ww),
                (2*uv-1).reshape(b*v,1,-1,2),mode='nearest',align_corners=False).reshape(b,v,-1)
            trustworthy=valid & (quality>.5) & torch.isfinite(surface) & (surface>0)
            residual=torch.where(trustworthy,(z-surface)/scale[:,None,None],torch.zeros_like(z))
            # Mild floor: unreliable/missing depth remains neutral; never removes a candidate.
            visibility=torch.where(trustworthy,.1+.9*torch.sigmoid((.03-residual)/.03),visibility)
            logits=logits+visibility.permute(0,2,1)[:,:,None,:].log()
        weights=masked_softmax(logits,amask,-1)
        fused=(weights[...,None]*value).sum(-2).reshape(B,N,D)
        fused,confidence,visual_residual=absolute_fusion(query,self.attention_output(fused),visibility,
            weights,self.fused_norm,self.absolute)
        d0=F.normalize(torch.einsum('bj,bjk->bk',cache['direction_world'].float(),frame),dim=-1)
        gaze_token=self.gaze_norm(person+self.direction_embedding(d0))
        current=d0;attentions=[]
        supported=valid.any(1)
        for block in self.blocks[:self.rounds]:
            gaze_token,fused,attention=block(gaze_token,fused,geom,direction,current,supported)
            current=F.normalize(d0+self.direction_head(gaze_token),dim=-1,eps=1e-8)
            attentions.append(attention)
        auxiliary=F.normalize(torch.einsum('bj,bkj->bk',current,frame),dim=-1,eps=1e-8)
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
        scene_weight=visibility if self.absolute else torch.ones_like(visibility)
        scene_summary=(tokens*p[:,None,:,None]*valid[...,None]*scene_weight[...,None]).sum(2)
        learned=self.inout_head(torch.cat([scene_summary,h,mass[...,None]],-1)).squeeze(-1).sigmoid()
        return dict(probabilities=p,log_probabilities=logp,valid=valid,uv=uv,
            gaze_xyz_m=gaze,reprojected_uv=out_uv,learned_inout_probability=learned,
            inout_probability=learned*gate,view_attention=weights.mean(2).permute(0,2,1),
            head_attention=beta,auxiliary_direction=auxiliary,
            gaze_direction=F.normalize(gaze-eye,dim=-1,eps=1e-8),occlusion_weight=visibility,
            interaction_attention=torch.stack(attentions,1) if attentions else None,
            point_visibility=confidence,visual_residual=visual_residual)
