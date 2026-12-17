"""Read-only loss-term diagnostic for C0500 (same method as loss_weight_diag_v1 for C0400).
For a checkpoint (or the seed initialisation) and NSAMP training samples: raw value of each term (KL, 1-cos of the output point,
region CE), weighted value, gradient norm of each WEIGHTED term on the parameters shared by all three terms, the share of each term
in the summed gradient norm, and pairwise gradient cosines. No training, no writes to run directories.
python -m experiments.c0500_ray_v1.diag_loss --dataset MVGT --fold Lab --variant C0500 --seed 42 --ckpt init|best_loss|best_3d"""
import argparse,json
import numpy as np,torch
from torch.nn import functional as F
from experiments.gaze_mixed400_best3d_v1 import run as r
from .common import *
from .data import Dataset
from .train import build,run_dir
def terms(p,y,x):
    q,good=r.targets(y,x)
    kl=(q*(q.clamp_min(1e-30).log()-p['log_probabilities'])).sum(-1)[good].mean()
    gt=F.normalize(y['target_xyz']-x['eye_xyz'],dim=-1,eps=1e-8)
    cosl=(1-(p['auxiliary_direction']*gt).sum(-1).clamp(-1,1))[good].mean()
    out=dict(kl=kl,dir=cosl)
    if 'region_id' in p:
        sup=p['valid'].any(1);star=(q*sup).argmax(-1);rs=p['region_id'].gather(1,star[:,None]).squeeze(1);ok=good&(rs>=0)
        out['ce']=-(p['region_log_prob'].gather(1,rs.clamp_min(0)[:,None]).squeeze(1))[ok].mean()
    deg=torch.rad2deg(torch.arccos((F.normalize(p['gaze_xyz_m']-x['eye_xyz'],dim=-1)*gt).sum(-1).clamp(-1,1)))[good].mean()
    return out,good,float(deg)
def main(a):
    spec=VARIANTS[a.variant];W=dict(kl=10.,dir=spec.get('direction_weight',10.),ce=spec.get('region_weight',0.))
    model,_=build(spec,a.seed)
    if a.ckpt!='init':
        c=torch.load(run_dir(a)/f'{a.ckpt}.pt',map_location='cpu',weights_only=False);model.load_state_dict(c['state_dict'])
    model.cuda().train()
    ds=Dataset(a.dataset,a.fold,spec,'train');idx=ds.usable_indices();rng=np.random.default_rng(0);idx=rng.permutation(idx)[:a.nsamp]
    params=[(n,q) for n,q in model.named_parameters() if q.requires_grad]
    raw={k:[] for k in W};grads={k:[] for k in W};degs=[]
    for s in range(0,len(idx),8):
        x,y,_=ds.batch(idx[s:s+8],'cuda');p=model(x);t,good,deg=terms(p,y,x)
        if not good.any():continue
        degs.append(deg)
        for k,v in t.items():
            model.zero_grad(set_to_none=True);(W[k]*v).backward(retain_graph=True)
            raw[k].append(float(v));grads[k].append(torch.cat([(q.grad if q.grad is not None else torch.zeros_like(q)).flatten() for _,q in params]).cpu())
    # shared parameters: those that receive a nonzero gradient from every active term in the first batch
    active=[k for k in W if raw[k]]
    G={k:torch.stack(grads[k]).mean(0) for k in active}
    shared=torch.ones_like(G[active[0]],dtype=torch.bool)
    for k in active:shared&=torch.stack(grads[k]).abs().sum(0)>0
    res=dict(dataset=a.dataset,fold=a.fold,variant=a.variant,seed=a.seed,ckpt=a.ckpt,nsamp=int(len(idx)),weights=W,shared_params=int(shared.sum()),
        mean_output_angle_deg=float(np.mean(degs)),terms={})
    norms={k:float(G[k][shared].norm()) for k in active}
    perbatch={k:float(np.mean([g[shared].norm() for g in grads[k]])) for k in active}
    tot=sum(norms.values());totb=sum(perbatch.values());vtot=sum(W[k]*np.mean(raw[k]) for k in active)
    for k in active:
        res['terms'][k]=dict(raw=float(np.mean(raw[k])),weighted=float(W[k]*np.mean(raw[k])),value_share=float(W[k]*np.mean(raw[k])/vtot),
            grad_norm_mean_gradient=norms[k],grad_share_mean_gradient=norms[k]/tot,grad_norm_per_batch=perbatch[k],grad_share_per_batch=perbatch[k]/totb)
    res['grad_cosine']={f'{i}-{j}':float(F.cosine_similarity(G[i][shared],G[j][shared],dim=0)) for n,i in enumerate(active) for j in active[n+1:]}
    p=OUT/'diag_loss'/f'{a.dataset}_{a.fold}_{a.variant}_s{a.seed}_{a.ckpt}.json';write(p,res);print(json.dumps(res,indent=1))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--dataset',default='MVGT');ap.add_argument('--fold',default='Lab');ap.add_argument('--variant',default='C0500')
    ap.add_argument('--seed',type=int,default=42);ap.add_argument('--ckpt',default='best_loss');ap.add_argument('--nsamp',type=int,default=400);main(ap.parse_args())
