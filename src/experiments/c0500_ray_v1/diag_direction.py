"""Test-set error of the gaze DIRECTION itself after each gaze<->candidate interaction round (read-only, no training).
For models with the C0400 interaction blocks (C0400 B0 from c0400_ablation_v1; c0500 R0/R1/R4-R7), the direction after round k is
normalize(d0 + direction_head(gaze_token_k)) in the local frame, mapped to world. Angles are against (target - dataset eye):
MVGT E_ref, GFIE annotation eye. Also reports the initial direction d0 and the final output point direction.
python -m experiments.c0500_ray_v1.diag_direction"""
import json,os
import numpy as np,torch
from torch.nn import functional as F
from .common import *
from . import data as D
from .train import build
from .data import eval_target_eye
def ang(a,b):
    a=a/np.linalg.norm(a,axis=-1,keepdims=True);b=b/np.linalg.norm(b,axis=-1,keepdims=True)
    return np.degrees(np.arccos(np.clip((a*b).sum(-1),-1,1)))
def run(model,batches,rows_of,dataset):
    toks=[];hs=[b.register_forward_hook(lambda m,i,o:toks.append(o[0])) for b in model.blocks[:model.rounds]]
    out={'initial':[],'round1':[],'round2':[],'final_point':[]};ids=[]
    with torch.inference_mode():
        for x,idx in batches:
            toks.clear();p=model(x);frame=x['local_frame'].float()
            d0=F.normalize(torch.einsum('bj,bjk->bk',x['direction_world'].float(),frame),dim=-1)
            dirs=[F.normalize(torch.einsum('bj,bkj->bk',F.normalize(d0+model.direction_head(t),dim=-1,eps=1e-8),frame),dim=-1) for t in toks]
            for j,i in enumerate(idx):
                row=rows_of(i);T,E=eval_target_eye(dataset,row)
                if T is None or E is None:continue
                g=T-E;ids.append(row['sample_id'])
                out['initial'].append(ang(x['direction_world'][j].cpu().numpy(),g))
                for k,dk in enumerate(dirs):out[f'round{k+1}'].append(ang(dk[j].cpu().numpy(),g))
                out['final_point'].append(ang(p['gaze_xyz_m'][j].cpu().numpy()-E,g))
    for h in hs:h.remove()
    return {k:np.array(v) for k,v in out.items()},ids
def c0500(dataset,fold,variant,seed,sel):
    spec=VARIANTS[variant];ck=OUT/'runs'/dataset/fold/variant/f'seed{seed}'/f'{sel}.pt'
    if not ck.exists():return None
    m,_=build(spec,seed);m.load_state_dict(torch.load(ck,map_location='cpu',weights_only=False)['state_dict']);m.cuda().eval()
    ds=D.Dataset(dataset,fold,spec,'test',labels=False);act=ds.usable_indices()
    batches=((ds.batch(act[s:s+8],'cuda')[0],act[s:s+8]) for s in range(0,len(act),8))
    return run(m,batches,lambda i:ds.rows[i],dataset)
def b0(fold,seed,sel):
    from experiments.c0400_ablation_v1 import common as AC,data as AD
    from experiments.c0400_ablation_v1.model import build as ab
    cfg=AC.Config('MVGT',fold,'B0',seed);ck=cfg.run/f'{sel}.pt'
    if not ck.exists() and cfg.reuse:ck=cfg.reuse/f'{sel}.pt'   # seed42 B0 reused from the lambda sweep (same model)
    m,_=ab(cfg.spec,seed);m.load_state_dict(torch.load(ck,map_location='cpu',weights_only=False)['state_dict']);m.cuda().eval()
    ds=AD.Dataset(cfg,'test',labels=False);act=ds.usable_indices()
    batches=((ds.batch(act[s:s+8],'cuda')[0],act[s:s+8]) for s in range(0,len(act),8))
    return run(m,batches,lambda i:ds.rows[i],'MVGT')
def main():
    res={}
    jobs=[('MVGT',f,v,s) for v in ['B0','R1','R4','R5','R6','R7'] for f in ['Commons','Kitchen','Lab','Shop'] for s in [42,43]]+\
         [('GFIE','official',v,42) for v in ['R0','R1','R4','R5']]
    for ds,f,v,s in jobs:
        for sel in ['best_3d','best_loss']:
            r=b0(f,s,sel) if v=='B0' else c0500(ds,f,v,s,sel)
            if r is None:continue
            a,ids=r;res[f'{ds}/{f}/{v}/seed{s}/{sel}']=dict(n=len(ids),ids=ids,**{k:dict(mean=float(x.mean()),median=float(np.median(x)),values=x.round(4).tolist()) for k,x in a.items()})
            print(ds,f,v,s,sel,len(ids),{k:round(float(x.mean()),2) for k,x in a.items()},flush=True)
    write(OUT/'diag_direction.json',res)
if __name__=='__main__':main()
