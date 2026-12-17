"""Warm-up gradient-share check for R0a (angle-oriented loss), same measurement as diag_loss.py: per-term weighted gradient norm on
the parameters shared by all active terms, share of the summed norm (mean-gradient and per-batch), gradient cosine.
Terms follow the variant spec: KL with the angle target (kl_target='angle') or the isotropic target; direction = theta (rad) or 1-cos.
--warmup N trains a throw-away copy for N batches (Adam 1e-4, batch 8, the variant's full training loss) before measuring; measurement
samples are disjoint from the warm-up samples. Also reports the share each lambda in --lambdas would give (norms scale linearly).
Nothing is written into run directories.
python -m experiments.c0500_ray_v1.diag_angle --dataset GFIEft --variant R0a --seed 42 --warmup 1000"""
import argparse,json
import numpy as np,torch
from torch.nn import functional as F
from experiments.gaze_mixed400_best3d_v1 import run as r
from experiments.c0400_lossweight_v1.common import make_loss
from .common import *
from .data import Dataset
from .train import build,angle_targets,base_loss,theta_loss,region_loss
def terms(p,y,x,spec):
    if spec.get('kl_target')=='angle':q,good=angle_targets(y,x,spec['sigma_theta_deg'],spec['sigma_r_fraction'])
    else:q,good=r.targets(y,x)
    kl=(q*(q.clamp_min(1e-30).log()-p['log_probabilities'])).sum(-1)[good].mean()
    gt=F.normalize(y['target_xyz']-x['eye_xyz'],dim=-1,eps=1e-8);c=(p['auxiliary_direction']*gt).sum(-1)
    d=torch.acos(c.clamp(-1+1e-6,1-1e-6)) if spec.get('dir_form')=='theta' else 1-c.clamp(-1,1)
    deg=torch.rad2deg(torch.arccos((F.normalize(p['gaze_xyz_m']-x['eye_xyz'],dim=-1)*gt).sum(-1).clamp(-1,1)))[good].mean()
    return dict(kl=kl,dir=d[good].mean()),good,float(deg)
def main(a):
    spec=dict(VARIANTS[a.variant]);dw=a.dw if a.dw is not None else spec.get('direction_weight',10.);W=dict(kl=10.,dir=dw)
    model,_=build(spec,a.seed);torch.manual_seed(a.seed);model.cuda()
    ds=Dataset(a.dataset,a.fold,spec,'train');idx=np.random.default_rng(0).permutation(ds.usable_indices())
    wi,mi=idx[:a.warmup*8],idx[a.warmup*8:a.warmup*8+a.nsamp]
    hist=[]
    if a.warmup:
        loss=region_loss(theta_loss(base_loss(spec,0.),spec.get('dir_form')=='theta'),0.);opt=torch.optim.Adam(model.parameters(),lr=1e-4);model.train()
        for s in range(0,len(wi),8):
            x,y,_=ds.batch(wi[s:s+8],'cuda');p=model(x);v,det=loss(p,y,x,dw)
            if det['supervised_samples']:opt.zero_grad(set_to_none=True);v.backward();opt.step()
            if (s//8)%100==0:hist.append(dict(step=s//8,loss=float(v.detach()),kl=float(det['kl']),dir=float(det['direction'])));print('warm',hist[-1],flush=True)
    model.train();params=[q for q in model.parameters() if q.requires_grad];raw={k:[] for k in W};grads={k:[] for k in W};degs=[]
    for s in range(0,len(mi),8):
        x,y,_=ds.batch(mi[s:s+8],'cuda');p=model(x);t,good,deg=terms(p,y,x,spec)
        if not good.any():continue
        degs.append(deg)
        for k,v in t.items():
            model.zero_grad(set_to_none=True);(W[k]*v).backward(retain_graph=True);raw[k].append(float(v))
            grads[k].append(torch.cat([(q.grad if q.grad is not None else torch.zeros_like(q)).flatten() for q in params]).cpu())
    G={k:torch.stack(grads[k]).mean(0) for k in W};shared=torch.ones_like(G['kl'],dtype=torch.bool)
    for k in W:shared&=torch.stack(grads[k]).abs().sum(0)>0
    nm={k:float(G[k][shared].norm()) for k in W};pb={k:float(np.mean([g[shared].norm() for g in grads[k]])) for k in W}
    # all trainable parameters (R0: aux-direction head and point head share few parameters, so the shared subset is degenerate)
    na={k:float(G[k].norm()) for k in W};pa={k:float(np.mean([g.norm() for g in grads[k]])) for k in W}
    res=dict(dataset=a.dataset,variant=a.variant,seed=a.seed,warmup_batches=a.warmup,nsamp=int(len(mi)),weights=W,spec=spec,shared_params=int(shared.sum()),
        mean_output_angle_deg=float(np.mean(degs)),warmup_trace=hist,terms={k:dict(raw=float(np.mean(raw[k])),weighted=float(W[k]*np.mean(raw[k])),
        all_params_grad_norm_mean_gradient=na[k],all_params_grad_share_mean_gradient=na[k]/sum(na.values()),all_params_grad_norm_per_batch=pa[k],all_params_grad_share_per_batch=pa[k]/sum(pa.values()),
        grad_norm_mean_gradient=nm[k],grad_share_mean_gradient=nm[k]/sum(nm.values()),grad_norm_per_batch=pb[k],grad_share_per_batch=pb[k]/sum(pb.values())) for k in W},
        grad_cosine_kl_dir=float(F.cosine_similarity(G['kl'][shared],G['dir'][shared],dim=0)),grad_cosine_kl_dir_all_params=float(F.cosine_similarity(G['kl'],G['dir'],dim=0)),trainable_params=int(G['kl'].numel()))
    sh=lambda n,l:(l/dw*n['dir'])/(l/dw*n['dir']+n['kl'])
    res['dir_share_if_lambda']={str(l):dict(all_params_mean_gradient=sh(na,l),all_params_per_batch=sh(pa,l),shared_mean_gradient=sh(nm,l),shared_per_batch=sh(pb,l)) for l in a.lambdas}
    p=OUT/'diag_loss'/f'{a.dataset}_{a.fold}_{a.variant}_s{a.seed}_warm{a.warmup}_dw{dw:g}.json';write(p,res);print(json.dumps(res,indent=1))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--dataset',default='GFIEft');ap.add_argument('--fold',default='official');ap.add_argument('--variant',default='R0a')
    ap.add_argument('--seed',type=int,default=42);ap.add_argument('--warmup',type=int,default=1000);ap.add_argument('--nsamp',type=int,default=400)
    ap.add_argument('--dw',type=float,default=None);ap.add_argument('--lambdas',type=float,nargs='*',default=[2,3,5,7,10,15,20,30]);main(ap.parse_args())
