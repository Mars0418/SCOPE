"""C5: de-duplicated candidate ranker (no C0400 inheritance).
Each input enters exactly once:
  d0     -> defines the canonical eye frame (z = d0) in which all geometry is written; candidates were also generated around it.
            No cone prior, no direction embedding, no direction head.
  person -> one head token (optional), applied once as FiLM after scene context. Not added to queries or view tokens.
  views  -> fused once per candidate, only from views that can see it (hard occlusion mask).
Pipeline: candidate geometry token -> visible-view fusion -> scene self-attention -> (head FiLM) -> competition self-attention
-> score -> softmax -> probability-weighted mean.
Loss: 10*KL + 10*(1-cos(final point - eye, target - eye)); the direction term acts on the OUTPUT point, not an extra head."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from cvgte.model import camera_project
from cvgte.model_xyz_geometry import sample_maps
from cvgte.model_w7_person_view import masked_softmax
from cvgte.training import seed_everything

def mlp(i,d):return nn.Sequential(nn.Linear(i,d),nn.GELU(),nn.Linear(d,d))
def encoder(n,d,h=4,ff=256,dropout=0.):
    return nn.TransformerEncoder(nn.TransformerEncoderLayer(d,h,ff,dropout=dropout,activation='gelu',batch_first=True,norm_first=True),n,enable_nested_tensor=False)
def eye_frame(d):
    """Columns x,y,z with z=d (B,3,3)."""
    z=F.normalize(d,dim=-1);ref=torch.tensor([0.,1.,0.],device=d.device).expand_as(z)
    ref=torch.where((z[:,1].abs()>.99)[:,None],torch.tensor([1.,0.,0.],device=d.device).expand_as(z),ref)
    x=F.normalize(torch.cross(ref,z,dim=-1),dim=-1);y=torch.cross(z,x,dim=-1)
    return torch.stack([x,y,z],-1)

class C5(nn.Module):
    def __init__(self,semantic_dim=1152,d=128,heads=4,head_token=True,scene_layers=2,comp_layers=2,regions=False,voxel_cm=50.,aug=None,dropout=0.):
        super().__init__();self.d,self.heads,self.head_token,self.regions,self.voxel=d,heads,head_token,regions,voxel_cm
        # Training-only regularisation (C5r, 2026-11-01): dropout in all transformer layers and on the fused point tokens, plus
        # input augmentation applied in forward() only when self.training: initial-direction jitter, candidate dropout,
        # SigLIP channel dropout. aug=None keeps the original C5 behaviour exactly.
        self.aug=aug or {};self.drop=nn.Dropout(dropout)
        self.semantic=nn.Conv2d(semantic_dim,d,1)
        self.cand_geo=mlp(9,d);self.cand_norm=nn.LayerNorm(d)
        self.view_geo=mlp(8,d);self.view_norm=nn.LayerNorm(d)
        self.q=nn.Linear(d,d);self.k=nn.Linear(d,d);self.v=nn.Linear(d,d);self.fuse_out=nn.Linear(d,d);self.fuse_norm=nn.LayerNorm(d)
        self.scene=encoder(scene_layers,d,heads,dropout=dropout)
        if head_token:
            self.head_meta=mlp(10,d);self.head_norm=nn.LayerNorm(d);self.head_score=nn.Linear(d,1);self.missing_head=nn.Parameter(torch.zeros(d))
            self.film=nn.Linear(d,2*d);nn.init.zeros_(self.film.weight);nn.init.zeros_(self.film.bias)
        self.compete=encoder(comp_layers,d,heads,dropout=dropout)
        self.score=nn.Sequential(nn.Linear(d,d),nn.GELU(),nn.Linear(d,1))
        if regions:
            # C0500: candidates grouped into 50 cm voxel regions; region tokens talk to each other once; output is
            # P(region) * P(candidate | region), still decoded as the probability-weighted mean.
            self.region_geo=mlp(9,d);self.region_norm=nn.LayerNorm(d);self.region_sa=encoder(1,d,heads)
            self.region_back=nn.Linear(d,d);nn.init.zeros_(self.region_back.weight);nn.init.zeros_(self.region_back.bias)
            self.region_score=nn.Sequential(nn.Linear(d,d),nn.GELU(),nn.Linear(d,1))

    def augment(self,c):
        """Mutates the batch dict in place so the loss sees the same candidate mask as the model."""
        a=self.aug;dev=c['query_xyz_m'].device
        if a.get('dir_jitter_deg',0):
            d=F.normalize(c['direction_world'].float(),dim=-1);R=eye_frame(d)
            ang=torch.deg2rad(torch.randn(len(d),device=dev).abs()*a['dir_jitter_deg']);phi=torch.rand(len(d),device=dev)*2*math.pi
            tilt=torch.cos(phi)[:,None]*R[...,0]+torch.sin(phi)[:,None]*R[...,1]
            c['direction_world']=(torch.cos(ang)[:,None]*d+torch.sin(ang)[:,None]*tilt).to(c['direction_world'].dtype)
        if a.get('cand_drop',0):
            m=c['query_mask'].bool();keep=torch.rand(m.shape,device=dev)>=a['cand_drop'];new=m&keep
            empty=~new.any(-1);c['query_mask']=torch.where(empty[:,None],m,new)
        if a.get('feat_drop',0):
            sem=c['semantic'];keep=(torch.rand(sem.shape[:3],device=dev)>=a['feat_drop']).to(sem.dtype)[...,None,None]
            c['semantic']=sem*keep/(1-a['feat_drop'])
    def forward(self,c):
        if self.training and self.aug:self.augment(c)
        pts=c['query_xyz_m'].float();mask=c['query_mask'].bool();B,N,_=pts.shape;D=self.d
        if not mask.any(-1).all():raise ValueError('empty candidates require abstention')
        sem=c['semantic'].float();_,V,C,H,W=sem.shape
        maps=self.semantic(sem.reshape(B*V,C,H,W)).reshape(B,V,D,H,W)
        eye=c['eye_xyz'].float();scale=c['scene_scale_m'].float().clamp_min(1e-8)
        d0=F.normalize(c['direction_world'].float(),dim=-1);R=eye_frame(d0)
        # candidate geometry in the eye frame
        rel=torch.einsum('bnj,bjk->bnk',pts-eye[:,None],R)/scale[:,None,None]
        r=torch.linalg.vector_norm(rel,dim=-1).clamp_min(1e-8);u=rel/r[...,None]
        theta=torch.acos(u[...,2].clamp(-1,1))
        geo=torch.cat([rel,u,torch.log1p(r)[...,None],theta[...,None],torch.cos(theta)[...,None]],-1)
        query=self.cand_norm(self.cand_geo(geo))
        # views: projection, hard visibility
        uv,z,valid=camera_project(pts,c['K'],c['RT'],c['image_hw'])
        uv=torch.nan_to_num(uv,nan=-10.,posinf=10.,neginf=-10.);valid=valid&mask[:,None]
        feat=sample_maps(maps,uv);valid=valid&torch.isfinite(feat).all(-1);feat=torch.nan_to_num(feat)
        projected=valid
        surf=sample_maps(c['depth_m'].float()[:,:,None],uv).squeeze(-1)
        b,v,hh,ww=c['depth_valid'].shape
        q=F.grid_sample(c['depth_valid'].float().reshape(b*v,1,hh,ww),(2*uv-1).reshape(b*v,1,-1,2),mode='nearest',align_corners=False).reshape(b,v,-1)
        trust=valid&(q>.5)&torch.isfinite(surf)&(surf>0)
        resid=torch.where(trust,(z-surf)/scale[:,None,None],torch.zeros_like(z))
        valid=valid&(~trust|(resid<=.03))
        RT=c['RT'].float();centers=-torch.einsum('bvji,bvj->bvi',RT[...,:3],RT[...,3])
        obs=torch.einsum('bvnj,bjk->bvnk',F.normalize(pts[:,None]-centers[:,:,None],dim=-1,eps=1e-8),R)
        fwd=torch.einsum('bvj,bjk->bvk',RT[:,:,2,:3],R)[:,:,None].expand(-1,-1,N,-1)
        tok=self.view_norm(feat+self.view_geo(torch.cat([uv,obs,fwd],-1)))           # B,V,N,D
        dh=D//self.heads
        Q=self.q(query).reshape(B,N,self.heads,dh);K=self.k(tok).reshape(B,V,N,self.heads,dh).permute(0,2,3,1,4)
        Vv=self.v(tok).reshape(B,V,N,self.heads,dh).permute(0,2,3,1,4)
        logit=(Q[:,:,:,None]*K).sum(-1)/math.sqrt(dh)
        am=valid.permute(0,2,1)[:,:,None].expand(-1,-1,self.heads,-1)
        w=masked_softmax(logit,am,-1)                                                     # zero for unseen candidates
        fused=(w[...,None]*Vv).sum(-2).reshape(B,N,D)
        x=self.fuse_norm(query+self.drop(self.fuse_out(fused)))
        supported=projected.any(1)
        if not supported.any(-1).all():raise ValueError('no projection support; abstain')
        pad=~supported
        x=self.scene(x,src_key_padding_mask=pad)
        if self.regions:
            rid=torch.full((B,N),-1,dtype=torch.long,device=pts.device);keys=torch.floor(pts/self.voxel).long()
            for i in range(B):
                _,inv=torch.unique(keys[i][supported[i]],dim=0,return_inverse=True);rid[i,supported[i]]=inv
            Rn=int(rid.max())+1;M=(rid[:,None,:]==torch.arange(Rn,device=pts.device)[None,:,None]).float()   # B,R,N
            cnt=M.sum(-1);rpad=cnt==0;cn=cnt.clamp_min(1)[...,None]
            rt=self.region_norm(torch.einsum('brn,bnd->brd',M,x)/cn+self.region_geo(torch.einsum('brn,bnf->brf',M,geo)/cn))
            rt=self.region_sa(rt,src_key_padding_mask=rpad)
            x=x+self.region_back(torch.einsum('brn,brd->bnd',M,rt))
        if self.head_token:
            hp=torch.nan_to_num(sample_maps(maps,c['head_uv'].float()));hpv=c['head_point_valid'].bool();hv=c['head_valid'].bool()
            h=(hp*hpv[...,None]).sum(2)/hpv.sum(2).clamp_min(1)[...,None]
            h=self.head_norm(h+self.head_meta(c['head_metadata'].float()))
            beta=masked_softmax(self.head_score(h).squeeze(-1),hv,1)
            h=torch.where(hv.any(1)[:,None],(h*beta[...,None]).sum(1),self.missing_head[None])
            g,bb=self.film(h).chunk(2,-1);x=x*(1+g[:,None])+bb[:,None]
        x=self.compete(x,src_key_padding_mask=pad)
        s=self.score(x).squeeze(-1).masked_fill(pad,-1e8)
        extra={}
        if self.regions:
            cn=M.sum(-1).clamp_min(1)[...,None]
            rl=self.region_score(torch.einsum('brn,bnd->brd',M,x)/cn).squeeze(-1).masked_fill(rpad,-1e8)
            logPR=torch.log_softmax(rl,-1)                                                      # B,R
            lse=torch.logsumexp(s[:,None,:].masked_fill(M==0,-1e8),-1)                          # B,R
            r0=rid.clamp_min(0)
            logp=(logPR.gather(1,r0)+s-lse.gather(1,r0)).masked_fill(pad,-1e8)
            logp=logp-torch.logsumexp(logp,-1,keepdim=True)
            extra=dict(region_id=rid,region_log_prob=logPR,region_count=(~rpad).sum(-1))
        else:logp=torch.log_softmax(s,-1)
        p=logp.exp()*supported
        gaze=(p[...,None]*pts).sum(1)
        ouv,_,_=camera_project(gaze[:,None],c['K'],c['RT'],c['image_hw'])
        half=torch.full((B,V),.5,device=pts.device)
        return dict(probabilities=p,log_probabilities=logp,valid=valid,gaze_xyz_m=gaze,reprojected_uv=ouv.squeeze(2),
            learned_inout_probability=half,inout_probability=half,auxiliary_direction=F.normalize(gaze-eye,dim=-1,eps=1e-8),
            gaze_direction=F.normalize(gaze-eye,dim=-1,eps=1e-8),**extra)

def build(spec,seed):
    seed_everything(seed);a=dict(head_token=spec.get('head_token',True),scene_layers=2,comp_layers=2,d=128,heads=4,regions=spec.get('regions',False),
        aug=spec.get('aug'),dropout=spec.get('dropout',0.))
    return C5(**a),dict(a,model='C0500' if a['regions'] else 'C5')
