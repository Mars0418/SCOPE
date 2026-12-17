"""C0600 pre-training check (no checkpoints or results written to runs/): gradient share of 10*KL / w_io*BCE / 10*theta2 at
initialisation and after a short warm-up (WARM Adam steps on train samples), on all parameters and on parameters shared by every
active term. Also ray angles (initial / round1 / round2) and region statistics. Output: outputs/c0500_ray_v1/diag_c6/<ds>.json
python -m experiments.c0500_ray_v1.diag_c6 --dataset MVGT --fold Lab --warm 300"""
import argparse,json,time
import numpy as np,torch
from torch.nn import functional as F
from experiments.gaze_mixed400_best3d_v1 import run as r
from .common import *
from .data import Dataset
from .train import build,c6_loss
def terms(p,y,x,wb,dw=10.):
    q,good=r.targets(y,x);qk=torch.einsum('bn,bnk->bk',q,p['assignment'].detach());qk=qk/qk.sum(-1,keepdim=True).clamp_min(1e-30)
    out={'kl':10*((qk*(qk.clamp_min(1e-30).log()-p['region_log_prob'])).sum(-1))[good].mean()}
    gt=F.normalize(y['target_xyz']-x['eye_xyz'],dim=-1)
    out['dir']=dw*torch.acos((p['auxiliary_direction']*gt).sum(-1).clamp(-1+1e-6,1-1e-6))[good].mean()
    mk=y['inout_valid'].bool()
    if wb and mk.any():out['bce']=wb*F.binary_cross_entropy(p['inout_probability'][mk].clamp(1e-6,1-1e-6),y['inout'][mk].float())
    ang=lambda d:float(torch.rad2deg(torch.acos((F.normalize(d.float(),dim=-1)*gt).sum(-1).clamp(-1,1)))[good].mean())
    A=p['assignment'];sz=A.sum(1)/A.sum((1,2))[:,None].clamp_min(1e-12)
    eff=float(torch.exp(-(sz.clamp_min(1e-12)*sz.clamp_min(1e-12).log()).sum(-1)).mean());top=float(p['region_prob'].max(-1).values.mean())
    return out,dict(effective_regions=eff,largest_region_share=float(sz.max(-1).values.mean()),top_region_prob=top,initial=ang(x['direction_world']),round1=ang(p['ray_round1']),round2=ang(p['auxiliary_direction']),
        top_centroid_cm=float(torch.linalg.vector_norm(p['gaze_xyz_m']-y['target_xyz'],dim=-1)[good].mean()))
def measure(m,ds,idx,wb):
    dw=ds.spec['direction_weight']
    m.train();params=[q for q in m.parameters()];G={};raw={};angs=[]
    for s in range(0,len(idx),8):
        x,y,_=ds.batch(idx[s:s+8],'cuda');p=m(x);t,a=terms(p,y,x,wb,dw);angs.append(a)
        for k,v in t.items():
            m.zero_grad(set_to_none=True);v.backward(retain_graph=True);raw.setdefault(k,[]).append(float(v))
            G.setdefault(k,[]).append(torch.cat([(q.grad if q.grad is not None else torch.zeros_like(q)).flatten() for q in params]).cpu())
    act=list(G);gm={k:torch.stack(G[k]).mean(0) for k in act};shared=torch.ones_like(gm[act[0]],dtype=torch.bool)
    for k in act:shared&=torch.stack(G[k]).abs().sum(0)>0
    na={k:float(gm[k].norm()) for k in act};ns={k:float(gm[k][shared].norm()) for k in act}
    return dict(weighted={k:float(np.mean(v)) for k,v in raw.items()},grad_share_all={k:na[k]/sum(na.values()) for k in act},
        grad_share_shared={k:ns[k]/sum(ns.values()) for k in act},shared_params=int(shared.sum()),
        angles={k:float(np.mean([a[k] for a in angs])) for k in angs[0]})
def main(a):
    spec=VARIANTS['C0600'];wb=1. if a.dataset=='MVGT' else 0.;m,_=build(spec,42);m.cuda()
    tr=Dataset(a.dataset,a.fold,spec,'train');idx=np.random.default_rng(0).permutation(tr.usable_indices());probe=idx[:200]
    res=dict(dataset=a.dataset,fold=a.fold,direction_weight=tr.spec['direction_weight'],pos_temp=spec['pos_temp'],app_temp=spec['app_temp'],init=measure(m,tr,probe,wb))
    opt=torch.optim.Adam(m.parameters(),lr=1e-4);loss=c6_loss(wb);order=idx[200:];t0=time.time();step=0
    while step<a.warm:
        for s in range(0,len(order),8):
            x,y,_=tr.batch(order[s:s+8],'cuda');v,_=loss(m(x),y,x,tr.spec['direction_weight']);opt.zero_grad();v.backward();opt.step();step+=1
            if step>=a.warm:break
    res['warm_steps']=step;res['warm_seconds']=time.time()-t0;res['after_warm']=measure(m,tr,probe,wb)
    va=Dataset(a.dataset,a.fold,spec,'val');vi=va.usable_indices()[:200];res['after_warm_val']=measure(m,va,vi,wb)
    write(OUT/'diag_c6'/f'{a.dataset}_{a.fold}.json',res);print(json.dumps(res,indent=1))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--dataset',default='MVGT');ap.add_argument('--fold',default='Lab');ap.add_argument('--warm',type=int,default=300)
    main(ap.parse_args())
