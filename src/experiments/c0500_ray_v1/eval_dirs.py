"""Test-set angle of the directions decoded from the gaze/person token (d1 = round-1 current, d2 = round-2 current = auxiliary
direction, the one supervised by the direction loss), next to the initial d0 and the output-point direction (G-E). GFIE test,
best_loss and best_3d. Inference only. d1/d2 are read through a forward hook on direction_head (rounds share it); d2 rebuilt from the
hook must equal p['auxiliary_direction'] (asserted). GT direction = T - E (GFIE annotated target point and eye).
python -m experiments.c0500_ray_v1.eval_dirs"""
import json,numpy as np,torch
from torch.nn import functional as F
from .common import *
from .data import Dataset,eval_target_eye
from .train import build,run_dir,decode_prediction
from types import SimpleNamespace as NS
RUNS=[('R0',[42]),('R0e',[42,43]),('R0e_noapp',[42,43]),('R1',[42]),('R4',[42]),('R5',[42]),('R6',[42,43]),('R8',[42,43]),
      ('R8-A2',[42,43]),('R8-ang',[42,43]),('R9',[42,43])]
def ang(a,b):
    a=a/np.linalg.norm(a,axis=-1,keepdims=True);b=b/np.linalg.norm(b,axis=-1,keepdims=True)
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(a,b),axis=-1),(a*b).sum(-1)))
def run(v,seed,sel):
    a=NS(dataset='GFIE',fold='official',variant=v,seed=seed);spec=VARIANTS[v]
    c=torch.load(run_dir(a)/(sel+'.pt'),map_location='cpu',weights_only=False)
    m,_=build(spec,seed);m.load_state_dict(c['state_dict']);m.cuda().eval()
    outs=[];m.direction_head.register_forward_hook(lambda mod,i,o:outs.append(o))
    te=Dataset('GFIE','official',spec,'test',labels=False);ix=te.usable_indices();R={k:[] for k in ['d0','d1','d2','point']}
    with torch.inference_mode():
        for s in range(0,len(ix),8):
            b=ix[s:s+8];x,_,_=te.batch(b,'cuda');outs.clear();p=m(x)
            frame=x['local_frame'].float();d0=F.normalize(torch.einsum('bj,bjk->bk',x['direction_world'].float(),frame),dim=-1)
            assert len(outs)==2
            dl=[F.normalize(torch.einsum('bj,bkj->bk',F.normalize(d0+o,dim=-1,eps=1e-8),frame),dim=-1,eps=1e-8) for o in outs]
            assert float((dl[1]-p['auxiliary_direction']).abs().max())<1e-5
            g=decode_prediction(p,x,'global_mean')['gaze_xyz_m'].cpu().numpy()
            T=[];E=[]
            for i in b:
                t,e=eval_target_eye('GFIE',te.rows[i]);T.append(t);E.append(e)
            gt=np.array(T)-np.array(E)
            R['d0'].append(ang(x['direction_world'].float().cpu().numpy(),gt));R['d1'].append(ang(dl[0].cpu().numpy(),gt))
            R['d2'].append(ang(dl[1].cpu().numpy(),gt));R['point'].append(ang(g-np.array(E),gt))
    R={k:np.concatenate(v_) for k,v_ in R.items()}
    st=lambda z:dict(mean=float(z.mean()),median=float(np.median(z)))
    return dict(variant=v,seed=seed,selection=sel,epoch=c['epoch'],n=int(len(R['d0'])),**{k:st(z) for k,z in R.items()},
                d2_better_than_point=float((R['d2']<R['point']).mean()),d1_better_than_d2=float((R['d1']<R['d2']).mean()))
def main():
    res=[]
    for v,ss in RUNS:
        for s in ss:
            for sel in ['best_loss','best_3d']:
                r=run(v,s,sel);res.append(r);print(json.dumps(r),flush=True)
    write(OUT/'diag_token_direction_gfie.json',dict(runs=res,utc=now(),gt='T-E (GFIE annotated 3D target and eye); point=global_mean'))
if __name__=='__main__':main()
