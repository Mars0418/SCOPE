"""C0600: grouped regions + two-round ray refinement (design doc section 12 + 10-30 revisions).
Point i: appearance token a_i (visible-view SigLIP fusion), geometry g_i(d) relative to the current ray d, confidence logit
c_i = -theta_i^2/(2 sigma^2). Appearance self-attention (2 layers) -> ONE non-learnable soft grouping into K regions (no gradient; fixed afterwards) ->
two rounds of {ray reads regions -> ray rotates; geometry recomputed; regions read their members + ray (GRU), region self-attention,
region confidence update} -> region probability P_k = softmax(MLP(region tokens)).
3D output = centroid of the most probable region (primary); sum_k P_k mu_k reported as region_mean.
Loss (see train.c6_loss): 10*KL(q_region || P) + w_io*BCE + 10*theta_2 (radians, round-2 ray only)."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from cvgte.model import camera_project
from cvgte.model_xyz_geometry import sample_maps
from cvgte.model_w7_person_view import masked_softmax
from cvgte.training import seed_everything
from .model_c5 import mlp,encoder,eye_frame

def ray_geometry(pts,eye,scale,d):
    """theta (rad), sin/cos azimuth, log distance, position in the ray frame / scale -> (B,N,7), theta (B,N)."""
    R=eye_frame(d);rel=torch.einsum('bnj,bjk->bnk',pts-eye[:,None],R)/scale[:,None,None]
    r=torch.linalg.vector_norm(rel,dim=-1).clamp_min(1e-8);u=rel/r[...,None]
    th=torch.acos(u[...,2].clamp(-1+1e-6,1-1e-6));ph=torch.atan2(u[...,1],u[...,0])
    return torch.cat([th[...,None],torch.sin(ph)[...,None],torch.cos(ph)[...,None],torch.log1p(r)[...,None],rel],-1),th,R

class C6(nn.Module):
    def __init__(self,semantic_dim=1152,d=128,heads=4,K=32,app_layers=2,pos_temp=.05,app_temp=1.,kmeans_iters=5):
        super().__init__();self.d,self.heads,self.K,self.pos_temp,self.app_temp,self.kmeans_iters=d,heads,K,pos_temp,app_temp,kmeans_iters
        self.semantic=nn.Conv2d(semantic_dim,d,1)
        self.geo=mlp(7,d)
        self.view_geo=mlp(8,d);self.view_norm=nn.LayerNorm(d)
        self.q=nn.Linear(d,d);self.k=nn.Linear(d,d);self.v=nn.Linear(d,d);self.app_out=nn.Linear(d,d);self.app_norm=nn.LayerNorm(d)
        self.unseen=nn.Parameter(torch.zeros(d))
        self.app_sa=encoder(app_layers,d,heads)
        self.region_init=nn.Linear(d,d);self.region_norm=nn.LayerNorm(d)
        self.head_meta=mlp(10,d);self.head_norm=nn.LayerNorm(d);self.head_score=nn.Linear(d,1);self.missing_head=nn.Parameter(torch.zeros(d))
        self.ray_init=mlp(d,d);self.ray_norm=nn.LayerNorm(d)
        self.rq=nn.Linear(d,d);self.rk=nn.Linear(d,d);self.rv=nn.Linear(d,d);self.ray_attn_norm=nn.LayerNorm(d)
        self.ray_ff=mlp(d,d);self.ray_ff_norm=nn.LayerNorm(d)
        self.ray_delta=nn.Sequential(nn.Linear(d,d),nn.GELU(),nn.Linear(d,2));nn.init.zeros_(self.ray_delta[-1].weight);nn.init.zeros_(self.ray_delta[-1].bias)
        self.msg_v=nn.Linear(d,d);self.msg_ray=nn.Linear(d,d);self.gru=nn.GRUCell(d,d);self.region_sa=encoder(1,d,heads)
        self.conf_delta=nn.Sequential(nn.Linear(2*d,d),nn.GELU(),nn.Linear(d,1));nn.init.zeros_(self.conf_delta[-1].weight);nn.init.zeros_(self.conf_delta[-1].bias)
        self.region_score=nn.Sequential(nn.Linear(3*d+1,d),nn.GELU(),nn.Linear(d,1))
        self.inout=nn.Sequential(nn.Linear(2*d,d),nn.GELU(),nn.Linear(d,1))

    def forward(self,c):
        pts=c['query_xyz_m'].float();mask=c['query_mask'].bool();B,N,_=pts.shape;D=self.d
        if not mask.any(-1).all():raise ValueError('empty candidates require abstention')
        sem=c['semantic'].float();_,V,C,H,W=sem.shape
        maps=self.semantic(sem.reshape(B*V,C,H,W)).reshape(B,V,D,H,W)
        eye=c['eye_xyz'].float();scale=c['scene_scale_m'].float().clamp_min(1e-8)
        d=F.normalize(c['direction_world'].float(),dim=-1);sigma=torch.deg2rad(c['ray_sigma_deg'].float())
        gfeat,th,R=ray_geometry(pts,eye,scale,d);g=self.geo(gfeat)
        # appearance: visible-view fusion (hard occlusion mask), queried by the point geometry
        uv,z,valid=camera_project(pts,c['K'],c['RT'],c['image_hw'])
        uv=torch.nan_to_num(uv,nan=-10.,posinf=10.,neginf=-10.);valid=valid&mask[:,None]
        feat=sample_maps(maps,uv);valid=valid&torch.isfinite(feat).all(-1);feat=torch.nan_to_num(feat);projected=valid
        surf=sample_maps(c['depth_m'].float()[:,:,None],uv).squeeze(-1);b,v,hh,ww=c['depth_valid'].shape
        qd=F.grid_sample(c['depth_valid'].float().reshape(b*v,1,hh,ww),(2*uv-1).reshape(b*v,1,-1,2),mode='nearest',align_corners=False).reshape(b,v,-1)
        trust=valid&(qd>.5)&torch.isfinite(surf)&(surf>0);resid=torch.where(trust,(z-surf)/scale[:,None,None],torch.zeros_like(z))
        valid=valid&(~trust|(resid<=.03))
        RT=c['RT'].float();cen=-torch.einsum('bvji,bvj->bvi',RT[...,:3],RT[...,3])
        obs=torch.einsum('bvnj,bjk->bvnk',F.normalize(pts[:,None]-cen[:,:,None],dim=-1,eps=1e-8),R)
        fwd=torch.einsum('bvj,bjk->bvk',RT[:,:,2,:3],R)[:,:,None].expand(-1,-1,N,-1)
        tok=self.view_norm(feat+self.view_geo(torch.cat([uv,obs,fwd],-1)));dh=D//self.heads
        Q=self.q(g).reshape(B,N,self.heads,dh);Kt=self.k(tok).reshape(B,V,N,self.heads,dh).permute(0,2,3,1,4)
        Vt=self.v(tok).reshape(B,V,N,self.heads,dh).permute(0,2,3,1,4)
        w=masked_softmax((Q[:,:,:,None]*Kt).sum(-1)/math.sqrt(dh),valid.permute(0,2,1)[:,:,None].expand(-1,-1,self.heads,-1),-1)
        a=self.app_norm(self.app_out((w[...,None]*Vt).sum(-2).reshape(B,N,D)))
        seen=valid.any(1);a=torch.where(seen[...,None],a,self.unseen.expand(B,N,D))
        sup=projected.any(1)
        if not sup.any(-1).all():raise ValueError('no projection support; abstain')
        pad=~sup
        a=self.app_sa(a+g,src_key_padding_mask=pad)                                  # share appearance; geometry as position code
        # one soft grouping: K seeds by farthest-point sampling in (position, appearance); assignment fixed afterwards
        with torch.no_grad():
            K=min(self.K,int(sup.sum(-1).min()));z_=torch.cat([pts/(.1*scale[:,None,None]),F.normalize(a,dim=-1)*2.],-1)
            seeds=torch.zeros(B,K,dtype=torch.long,device=pts.device);dist=torch.full((B,N),float('inf'),device=pts.device)
            cur=torch.where(sup,-th,torch.full_like(th,-1e9)).argmax(-1)                # start from the point closest to the initial ray
            for k in range(K):
                seeds[:,k]=cur;dk=((z_-z_.gather(1,cur[:,None,None].expand(-1,1,z_.shape[-1])))**2).sum(-1)
                dist=torch.minimum(dist,dk).masked_fill(pad,-1.);cur=dist.argmax(-1)
            # Non-learnable assignment (10-30 fix for collapse): fixed position temperature (pos_temp*scale)^2, pos_temp=0.05 plus appearance cosine
            # similarity / app_temp (1.0 since 10-30; 0.1 let appearance dominate), both without gradient, so the grouping cannot merge everything to make the KL trivial.
            # k-means refinement of the FPS seeds on positions (10-30): FPS alone puts seeds in sparse outskirts, so the dense
            # near-ray patch fell into one region (largest region 26-37%). Lloyd iterations move centres into dense areas.
            an=F.normalize(a,dim=-1);sp=pts.gather(1,seeds[...,None].expand(-1,-1,3)).clone()
            supf=sup.float()
            for _ in range(self.kmeans_iters):
                hard=((pts[:,:,None]-sp[:,None])**2).sum(-1).argmin(-1)                    # B,N
                oh=F.one_hot(hard,K).float()*supf[...,None]                               # B,N,K
                cnt=oh.sum(1);new=torch.einsum('bnk,bnj->bkj',oh,pts)/cnt.clamp_min(1)[...,None]
                sp=torch.where((cnt>0)[...,None],new,sp)
            oh=F.one_hot(((pts[:,:,None]-sp[:,None])**2).sum(-1).argmin(-1),K).float()*supf[...,None]
            sa=F.normalize(torch.einsum('bnk,bnd->bkd',oh,an)/oh.sum(1).clamp_min(1)[...,None]+1e-8,dim=-1)
            logit=-((pts[:,:,None]-sp[:,None])**2).sum(-1)/((self.pos_temp*scale[:,None,None])**2)+torch.einsum('bnd,bkd->bnk',an,sa)/self.app_temp
            A=torch.softmax(logit,-1)*sup[...,None].float()                            # B,N,K (no grad)
        wsum=A.sum(1).clamp_min(1e-6)                                                  # B,K
        m=torch.einsum('bnk,bnd->bkd',A,a)/wsum[...,None];mu=torch.einsum('bnk,bnj->bkj',A,pts)/wsum[...,None]
        c0=-(th**2)/(2*sigma[:,None]**2)
        Ck=torch.logsumexp(c0[:,:,None]+torch.log(A.clamp_min(1e-12)),1)               # B,K region confidence
        rpad=A.sum(1)<1e-3
        Gfeat,_,_=ray_geometry(mu,eye,scale,d);h=self.region_norm(self.region_init(m)+self.geo(Gfeat))
        # ray token: person (head) information enters once
        hp=torch.nan_to_num(sample_maps(maps,c['head_uv'].float()));hpv=c['head_point_valid'].bool();hv=c['head_valid'].bool()
        hh_=(hp*hpv[...,None]).sum(2)/hpv.sum(2).clamp_min(1)[...,None];hh_=self.head_norm(hh_+self.head_meta(c['head_metadata'].float()))
        beta=masked_softmax(self.head_score(hh_).squeeze(-1),hv,1)
        head=torch.where(hv.any(1)[:,None],(hh_*beta[...,None]).sum(1),self.missing_head[None])
        r=self.ray_norm(self.ray_init(head));rays=[]
        An=A/wsum[:,None,:]                                                            # member weights normalised per region
        for t in range(2):
            G=self.geo(ray_geometry(mu,eye,scale,d)[0])
            att=((self.rq(r)[:,None]*self.rk(h+G)).sum(-1)/math.sqrt(D)+Ck).masked_fill(rpad,-1e4).softmax(-1)
            r=self.ray_attn_norm(r+torch.einsum('bk,bkd->bd',att,self.rv(h+G)));r=self.ray_ff_norm(r+self.ray_ff(r))
            Rr=eye_frame(d);dl=self.ray_delta(r)
            d=F.normalize(d+dl[:,0:1]*Rr[...,0]+dl[:,1:2]*Rr[...,1],dim=-1);rays.append(d)
            gp=self.geo(ray_geometry(pts,eye,scale,d)[0]);G=self.geo(ray_geometry(mu,eye,scale,d)[0])
            msg=torch.einsum('bnk,bnd->bkd',An,self.msg_v(a+gp))+self.msg_ray(r)[:,None]
            h=self.gru(msg.reshape(-1,D),h.reshape(-1,D)).reshape(B,-1,D)
            h=self.region_sa(h+G,src_key_padding_mask=rpad)
            Ck=Ck+self.conf_delta(torch.cat([h,G],-1)).squeeze(-1)
        G=self.geo(ray_geometry(mu,eye,scale,d)[0])
        s=self.region_score(torch.cat([h,G,r[:,None].expand_as(h),Ck[...,None]],-1)).squeeze(-1).masked_fill(rpad,-1e8)
        logP=torch.log_softmax(s,-1);P=logP.exp()
        top=mu.gather(1,P.argmax(-1)[:,None,None].expand(-1,1,3)).squeeze(1);rmean=(P[...,None]*mu).sum(1)
        ouv,oz,_=camera_project(top[:,None],c['K'],c['RT'],c['image_hw']);ouv,oz=ouv.squeeze(2),oz.squeeze(2)
        gate=(torch.sigmoid(10*ouv)*torch.sigmoid(10*(1-ouv))).prod(-1)*torch.sigmoid(10*oz/scale[:,None])
        learned=torch.sigmoid(self.inout(torch.cat([r,(P[...,None]*h).sum(1)],-1)))[:,:1].expand(-1,V)
        return dict(region_log_prob=logP,region_prob=P,assignment=A,region_xyz=mu,gaze_xyz_m=top,region_mean_xyz=rmean,
            auxiliary_direction=rays[-1],ray_round1=rays[0],valid=valid,reprojected_uv=ouv,learned_inout_probability=learned,
            inout_probability=learned*gate,gaze_direction=F.normalize(top-eye,dim=-1,eps=1e-8),supported=sup)

def build(spec,seed):
    seed_everything(seed);a=dict(K=spec.get('K',32),app_layers=2,d=128,heads=4,pos_temp=spec.get('pos_temp',.05),app_temp=spec.get('app_temp',1.),kmeans_iters=spec.get('kmeans_iters',5));return C6(**a),dict(a,model='C0600')
