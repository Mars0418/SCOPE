"""C0400 scorer with an optional candidate self-attention (explicit forward, no class swapping).
Order (doc D'): fused point tokens -> pre self-attention (scene context among candidates) -> gaze interaction blocks
-> post self-attention (gaze-conditioned competition) -> point head. With self_attention=False the forward is identical to C0400."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from cvgte.model import camera_project
from cvgte.model_xyz_geometry import sample_maps
from cvgte.model_w7_person_view import masked_softmax
from cvgte.training import seed_everything
from experiments.gaze_visibility_count_v1.model import InteractionScorer,absolute_fusion
from .common import SA

def encoder(layers,d):
    if layers==0:return None
    layer=nn.TransformerEncoderLayer(d,SA['heads'],SA['ff'],dropout=0.,activation='gelu',batch_first=True,norm_first=True)
    return nn.TransformerEncoder(layer,layers,enable_nested_tensor=False)

def angle_block(block,q,points,geometry,directions,current,mask,key_extra,cone):
    # InteractionBlock.forward (gaze_visibility_count_v1) with the per-round candidate-current angle embedding added to the KEYS only;
    # the fixed soft-cone bias a*log c(theta) is applied only when cone=True. Everything else (value, reverse update) unchanged.
    B,N,D=points.shape;dh=D//block.heads
    query=block.q(q).reshape(B,block.heads,dh)
    key=block.k(points+key_extra).reshape(B,N,block.heads,dh).transpose(1,2)
    value=block.v(points).reshape(B,N,block.heads,dh).transpose(1,2)
    score=(query[:,:,None,:]*key).sum(-1)/math.sqrt(dh)
    if cone:
        from experiments.gaze_visibility_count_v1.model import soft_cone
        score=score+F.softplus(block.angular_strength)*soft_cone(directions,current)[:,None,:].log()
    weights=masked_softmax(score,mask[:,None,:].expand(-1,block.heads,-1),-1)
    update=(weights[...,None]*value).sum(-2).reshape(B,D)
    q=block.query_norm(q+block.output(update));q=block.ff_norm(q+block.feedforward(q))
    context=torch.cat([points,q[:,None,:].expand(-1,N,-1),geometry],-1)
    update=torch.sigmoid(block.reverse_gate(context))*block.reverse_value(context)
    points=points+block.reverse_scale*update*mask[...,None]
    return q,points,weights.mean(1)

class RayScorer(InteractionScorer):
    def __init__(self,self_attention=False,hard_visibility=False,no_appearance=False,visibility_ramp=None,visibility_edge=False,view_fusion=None,view_head_context=True,roi_radii=None,roi_depth=True,angle_key=False,angle_cone=True,iterative=False,interaction=True,**kw):
        super().__init__(**kw)
        self.self_attention=self_attention;self.hard_visibility=hard_visibility;self.no_appearance=no_appearance;self.interaction=bool(interaction)
        self.visibility_ramp=None if visibility_ramp is None else (float(visibility_ramp[0]),float(visibility_ramp[1]));self.visibility_edge=bool(visibility_edge)
        if self_attention:
            self.pre_sa=encoder(SA['pre_layers'],self.dimension);self.post_sa=encoder(SA['post_layers'],self.dimension)
        # R9 (2026-11-05, Mars): view fusion by per-view scores instead of query-key attention, and no W_h h_v in t_vi
        self.view_fusion=view_fusion;self.view_head_context=view_head_context
        if view_fusion=='score':
            D=self.dimension
            self.view_score=nn.Sequential(nn.Linear(2*D+1,D),nn.GELU(),nn.Linear(D,1))       # [s_vi ; gamma_vi=(W_g geo_vi, w_vi)] -> score
            self.token_mlp=nn.Sequential(nn.Linear(2*D+1,2*D),nn.GELU(),nn.Linear(2*D,D))   # [s_bar_i ; g_i ; all-occluded flag] -> token
        # A2 (2026-11-05, Mars): physical-radius ROI pooling of the appearance map around each (candidate, view) projection.
        # Created last and zero-initialised, so at initialisation the model equals the same variant without A2.
        self.roi_radii=None if roi_radii is None else [float(r) for r in roi_radii];self.roi_depth=bool(roi_depth)
        if roi_radii is not None:
            self.roi_proj=nn.Linear(len(self.roi_radii)*self.dimension,self.dimension);nn.init.zeros_(self.roi_proj.weight);nn.init.zeros_(self.roi_proj.bias)
        # R8-ang (2026-11-05, Mars): per-round candidate-current_t angle (cos, sin) embedded and added to the attention keys;
        # with angle_cone=False the fixed 15 deg soft-cone bias is removed (the network learns the angular preference itself).
        self.angle_key=bool(angle_key);self.angle_cone=bool(angle_cone)
        if angle_key:
            self.angle_emb=nn.ModuleList([nn.Linear(2,self.dimension) for _ in range(len(self.blocks))])
            for m in self.angle_emb:nn.init.zeros_(m.weight);nn.init.zeros_(m.bias)
        # R0-it (2026-11-06, Mars): cumulative direction residual d^(t+1)=normalize(d^(t)+W_dir^t h^(t+1)) with a per-round zero-init
        # W_dir (starts at d0 like R0); d^(t) is detached where it is the next round's cone centre / angle reference.
        self.iterative=bool(iterative)
        if iterative:
            self.direction_heads=nn.ModuleList([nn.Linear(self.dimension,3) for _ in range(len(self.blocks))])
            for m in self.direction_heads:nn.init.zeros_(m.weight);nn.init.zeros_(m.bias)

    def roi_features(self,maps,uv,z,cache):
        # A2. For each (candidate i, view v) and radius r (dataset length unit, cm): rho = f_g*r/z tokens (f_g = focal in feature-grid
        # units). A 3x3 sample grid spans [-rho, rho] around the projection; every sample reads a per-view feature pyramid of box
        # windows 1/3/5/9 tokens, interpolated in log2 between the two levels that bracket the sample spacing max(1, rho) (mip-map).
        # Depth filter: each sample is weighted by exp(-((d_sample - z)/r)^2 / 2) from the sensed depth raster (.5 where unknown),
        # so occluders in front and background behind the candidate are not pooled. Radii concatenated -> Linear -> 128 (zero init).
        B,V,D,H,W=maps.shape;N=uv.shape[2];K=cache['K'].float();hw=cache['image_hw'].float()
        zz=z.clamp_min(1e-3)[...,None]
        fx=(K[:,:,0,0]/hw[:,:,1])[:,:,None,None];fy=(K[:,:,1,1]/hw[:,:,0])[:,:,None,None]   # normalised focal
        g=torch.tensor([-1.,0.,1.],device=uv.device);oy,ox=torch.meshgrid(g,g,indexing='ij');off=torch.stack([ox.reshape(-1),oy.reshape(-1)],-1)
        flat=maps.reshape(B*V,D,H,W)
        pyr=torch.cat([flat]+[F.avg_pool2d(flat,k,1,k//2,count_include_pad=False) for k in (3,5,9)],1).reshape(B,V,4*D,H,W)
        lv=torch.log2(torch.tensor([1.,3.,5.,9.],device=uv.device))
        depth=cache['depth_m'].float()[:,:,None];dvalid=cache['depth_valid'].float()[:,:,None]
        outs=[]
        for r in self.roi_radii:
            rho=torch.cat([fx*r/zz,fy*r/zz],-1)                                   # (B,V,N,2) normalised half-width
            pos=(uv[:,:,:,None,:]+rho[:,:,:,None,:]*off).reshape(B,V,N*9,2)
            spacing=(rho[...,0]*W).clamp_min(1.)                                   # tokens between samples
            t=torch.log2(spacing).clamp(0.,float(lv[-1]))
            lo=(t[...,None]>=lv[1:]).sum(-1).clamp(max=len(lv)-2)                       # lower bracketing level
            a=((t-lv[lo])/(lv[lo+1]-lv[lo])).clamp(0.,1.)
            lw=torch.zeros(t.shape+(len(lv),),device=uv.device).scatter(-1,lo[...,None],(1-a)[...,None]).scatter_add(-1,(lo+1)[...,None],a[...,None])  # (B,V,N,4)
            f=sample_maps(pyr,pos).reshape(B,V,N,9,4,D)
            f=(torch.nan_to_num(f)*lw[:,:,:,None,:,None]).sum(4)
            if self.roi_depth:
                ds=sample_maps(depth,pos).reshape(B,V,N,9);dv=sample_maps(dvalid,pos).reshape(B,V,N,9)>.5
                w=torch.where(dv&(ds>0),torch.exp(-.5*((ds-z[...,None])/r)**2),torch.full_like(ds,.5))
            else:w=torch.ones(B,V,N,9,device=uv.device)
            outs.append((w[...,None]*f).sum(3)/w.sum(3,keepdim=True).clamp_min(1e-6))
        return self.roi_proj(torch.cat(outs,-1))

    def forward(self,cache):
        points=cache["query_xyz_m"].float();mask=cache["query_mask"].bool()
        if not mask.any(-1).all():raise ValueError("empty candidates require abstention")
        sem=cache["semantic"].float();B,V,C,H,W=sem.shape;N=points.shape[1];D=self.dimension
        maps=self.semantic_projection(sem.reshape(B*V,C,H,W)).reshape(B,V,D,H,W)
        if self.no_appearance:maps=torch.zeros_like(maps)   # appearance ablation (R0e_noapp)
        uv,z,valid=camera_project(points,cache["K"],cache["RT"],cache["image_hw"])
        uv=torch.nan_to_num(uv,nan=-10.,posinf=10.,neginf=-10.)
        valid=valid&mask[:,None,:]
        features=sample_maps(maps,uv)
        if self.roi_radii is not None:features=features+self.roi_features(maps,uv,z,cache)
        valid=valid&torch.isfinite(features).all(-1)
        features=torch.nan_to_num(features)*valid[...,None]
        hv=cache["head_valid"].bool()
        hpatch=torch.nan_to_num(sample_maps(maps,cache["head_uv"].float()))
        hpv=cache["head_point_valid"].bool()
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
        view_geo_emb=self.view_geometry(view_geo)
        tokens=self.view_norm(features+view_geo_emb+(self.head_context(h)[:,:,None,:] if self.view_head_context else 0.))
        dh=D//self.heads
        Q=self.q(query).reshape(B,N,self.heads,dh)
        K=self.k(tokens).reshape(B,V,N,self.heads,dh).permute(0,2,3,1,4)
        value=self.v(tokens).reshape(B,V,N,self.heads,dh).permute(0,2,3,1,4)
        logits=(Q[:,:,:,None,:]*K).sum(-1)/math.sqrt(dh)
        visibility=torch.ones_like(z);projected=valid
        if self.occlusion:
            surface=sample_maps(cache['depth_m'].float()[:,:,None],uv).squeeze(-1)
            b,v,hh,ww=cache['depth_valid'].shape
            quality=F.grid_sample(cache['depth_valid'].float().reshape(b*v,1,hh,ww),
                (2*uv-1).reshape(b*v,1,-1,2),mode='nearest',align_corners=False).reshape(b,v,-1)
            trustworthy=valid&(quality>.5)&torch.isfinite(surface)&(surface>0)
            if self.hard_visibility and self.visibility_edge:
                # edge check (R6r, 2026-11-05): r is measured against the DEEPEST valid surface in the 3x3 raster neighbourhood, so a
                # point next to a depth edge is hidden only if every nearby sensed surface lies in front of it
                dm=(cache['depth_m'].float()*cache['depth_valid'].float());bb,vv,h3,w3=dm.shape
                deep=F.max_pool2d(dm.reshape(bb*vv,1,h3,w3),3,1,1).reshape(bb,vv,h3,w3)
                surface=sample_maps(deep[:,:,None],uv).squeeze(-1);trustworthy=trustworthy&torch.isfinite(surface)&(surface>0)
            residual=torch.where(trustworthy,(z-surface)/scale[:,None,None],torch.zeros_like(z))
            if self.hard_visibility:
                # Hard per-(point,view) mask: a view whose sensed depth surface lies clearly in front of the point
                # (r>.03 scale) neither contributes features nor updates the point. Unknown depth stays allowed.
                # A candidate hidden in every view stays a candidate (the person may still see it) but gets no visual evidence.
                projected=valid
                if self.visibility_ramp is None:
                    seen=~trustworthy|(residual<=.03);valid=valid&seen;visibility=valid.float()
                else:
                    # R6r (2026-11-05, Mars): weight 1 while the point is at most lo*S behind the sensed surface, then linear
                    # down to 0 at hi*S; unknown depth stays 1. w=0 pairs are removed as in R6; 0<w<1 pairs enter the
                    # attention with log(w) added to their logits and with visibility w in the fusion.
                    lo,hi=self.visibility_ramp
                    w=torch.where(trustworthy,((hi-residual)/(hi-lo)).clamp(0,1),torch.ones_like(residual))
                    valid=valid&(w>0);visibility=w*valid.float()
                    logits=logits+visibility.clamp_min(1e-6).log().permute(0,2,1)[:,:,None,:]
            else:
                visibility=torch.where(trustworthy,.1+.9*torch.sigmoid((.03-residual)/.03),visibility)
                logits=logits+visibility.permute(0,2,1)[:,:,None,:].log()
        amask=valid.permute(0,2,1)[:,:,None,:].expand(-1,-1,self.heads,-1)
        weights=masked_softmax(logits,amask,-1)
        fused=(weights[...,None]*value).sum(-2).reshape(B,N,D)
        fused,confidence,visual_residual=absolute_fusion(query,self.attention_output(fused),visibility,weights,self.fused_norm,self.absolute)
        if self.view_fusion=='score':
            # score each (view, candidate) from its appearance s_vi and view geometry/visibility gamma_vi; softmax over the views that
            # survive the visibility rule (w>0), log w added so ramped views count less; only appearance is averaged. The geometry
            # query g_i takes no part in the view weights and is joined after fusion. All views hidden: s_bar=0, flag=1.
            score=self.view_score(torch.cat([features,view_geo_emb,visibility[...,None]],-1)).squeeze(-1)+visibility.clamp_min(1e-6).log()
            alpha=masked_softmax(score.masked_fill(~valid,-1e9),valid,1)
            hidden=~valid.any(1)
            sbar=torch.where(hidden[...,None],torch.zeros_like(features[:,0]),(alpha[...,None]*features).sum(1))
            fused=self.fused_norm(query+self.token_mlp(torch.cat([sbar,query,hidden[...,None].float()],-1)))
        supported=(projected if self.hard_visibility else valid).any(1)
        if not supported.any(-1).all():raise ValueError("no RGB projection support; abstain")
        if self.self_attention:fused=self.pre_sa(fused,src_key_padding_mask=~supported)
        d0=F.normalize(torch.einsum('bj,bjk->bk',cache['direction_world'].float(),frame),dim=-1)
        gaze_token=self.gaze_norm(person+self.direction_embedding(d0))
        current=d0;attentions=[];per_round=[]
        if self.interaction:
            for k,block in enumerate(self.blocks[:self.rounds]):
                centre=current.detach() if (self.iterative and k>0) else current
                if self.angle_key:
                    cc=centre[:,None,:].expand_as(direction);cos=(direction*cc).sum(-1).clamp(-1,1)
                    sin=torch.linalg.vector_norm(torch.cross(direction,cc,dim=-1),dim=-1)
                    extra=self.angle_emb[k](torch.stack([cos,sin],-1))
                    gaze_token,fused,attention=angle_block(block,gaze_token,fused,geom,direction,centre,supported,extra,self.angle_cone)
                else:gaze_token,fused,attention=block(gaze_token,fused,geom,direction,centre,supported)
                if self.iterative:current=F.normalize(current+self.direction_heads[k](gaze_token),dim=-1,eps=1e-8);per_round.append(current)
                else:current=F.normalize(d0+self.direction_head(gaze_token),dim=-1,eps=1e-8)
                attentions.append(attention)
        if self.self_attention:fused=self.post_sa(fused,src_key_padding_mask=~supported)
        auxiliary=F.normalize(torch.einsum('bj,bkj->bk',current,frame),dim=-1,eps=1e-8)
        score=self.point_head(fused).squeeze(-1).masked_fill(~supported,-1e8)
        logp=torch.log_softmax(score,-1);p=logp.exp()*supported
        gaze=(p[...,None]*points).sum(1)
        out_uv,out_z,_=camera_project(gaze[:,None],cache["K"],cache["RT"],cache["image_hw"])
        out_uv,out_z=out_uv.squeeze(2),out_z.squeeze(2)
        gate=(torch.sigmoid(self.gate_gamma*out_uv)*torch.sigmoid(self.gate_gamma*(1-out_uv))).prod(-1)
        gate=gate*torch.sigmoid(self.gate_gamma*out_z/scale[:,None])
        mass=(p[:,None,:]*valid).sum(-1)
        scene_weight=visibility if self.absolute else torch.ones_like(visibility)
        scene_summary=(tokens*p[:,None,:,None]*valid[...,None]*scene_weight[...,None]).sum(2)
        learned=self.inout_head(torch.cat([scene_summary,h,mass[...,None]],-1)).squeeze(-1).sigmoid()
        return dict(probabilities=p,log_probabilities=logp,valid=valid,uv=uv,gaze_xyz_m=gaze,reprojected_uv=out_uv,
            learned_inout_probability=learned,inout_probability=learned*gate,auxiliary_direction=auxiliary,
            gaze_direction=F.normalize(gaze-eye,dim=-1,eps=1e-8),
            **({'ray_round1':F.normalize(torch.einsum('bj,bkj->bk',per_round[0],frame),dim=-1,eps=1e-8)} if self.iterative else {}))

ARGS=dict(rounds=2,occlusion=True,semantic_dim=1152,dimension=128,heads=4,gate_gamma=10.,absolute=True,cone=True)
def build(spec,seed):
    hv=spec.get('hard_visibility',False);na=spec.get('no_appearance',False);extra=dict(no_appearance=True) if na else {}
    vr=spec.get('visibility_ramp')
    if vr is not None:extra['visibility_ramp']=list(vr)
    ve=bool(spec.get('visibility_edge',False))
    if ve:extra['visibility_edge']=True
    vf=spec.get('view_fusion');vh=spec.get('view_head_context',True)
    rr=spec.get('roi_radii');rd=spec.get('roi_depth',True)
    ak=bool(spec.get('angle_key',False));ac=bool(spec.get('angle_cone',True))
    if ak:extra.update(angle_key=True,angle_cone=ac)
    if rr is not None:extra.update(roi_radii=list(rr),roi_depth=rd)
    it=bool(spec.get('iterative',False))
    if it:extra['iterative']=True
    inter=bool(spec.get('interaction',True))
    if not inter:extra['interaction']=False
    occl=bool(spec.get('occlusion',True))
    if vf is not None:extra['view_fusion']=vf
    if not vh:extra['view_head_context']=False
    args=dict(ARGS);args['occlusion']=occl
    seed_everything(seed)
    return RayScorer(self_attention=spec['self_attention'],hard_visibility=hv,no_appearance=na,visibility_ramp=vr,visibility_edge=ve,view_fusion=vf,view_head_context=vh,roi_radii=rr,roi_depth=rd,angle_key=ak,angle_cone=ac,iterative=it,interaction=inter,**args),dict(args,self_attention=spec['self_attention'],hard_visibility=hv,sa=SA,**extra)
