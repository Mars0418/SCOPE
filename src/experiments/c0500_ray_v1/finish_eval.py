"""Test evaluation outside the training loop (inference only).
ego SEED : EgoBody R8, training stopped manually by Mars after epoch 11 (2026-11-06); evaluates best_3d/best_loss with the
           standard train.evaluate, writes result.json (status complete, stop='manual') and direction angles.
r10 SEED : GFIE R10 interim; snapshots the CURRENT best_loss.pt (training keeps running) as interim_best_loss_ep<E>.pt and
           evaluates it with train.evaluate into evaluation_interim_best_loss_ep<E>/; writes interim_best_loss.json.
Direction angles: d0, d1, d2 (via a hook on direction_head, d2 asserted == auxiliary_direction) and the output point (global_mean),
GT direction T-E. python -m experiments.c0500_ray_v1.finish_eval ego 42"""
import sys,json,shutil,numpy as np,torch
from torch.nn import functional as F
from types import SimpleNamespace as NS
from .common import *
from .data import Dataset,eval_target_eye
from .train import build,run_dir,evaluate,decode_prediction
def ang(a,b):
    a=a/np.linalg.norm(a,axis=-1,keepdims=True);b=b/np.linalg.norm(b,axis=-1,keepdims=True)
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(a,b),axis=-1),(a*b).sum(-1)))
def directions(a,spec,ckpt):
    c=torch.load(ckpt,map_location='cpu',weights_only=False);m,_=build(spec,a.seed);m.load_state_dict(c['state_dict']);m.cuda().eval()
    outs=[];m.direction_head.register_forward_hook(lambda mod,i,o:outs.append(o))
    te=Dataset(a.dataset,a.fold,spec,'test',labels=False);ix=te.usable_indices();R={k:[] for k in ['d0','d1','d2','point']}
    with torch.inference_mode():
        for s in range(0,len(ix),8):
            b=ix[s:s+8];x,_,_=te.batch(b,'cuda');outs.clear();p=m(x)
            fr=x['local_frame'].float();d0=F.normalize(torch.einsum('bj,bjk->bk',x['direction_world'].float(),fr),dim=-1)
            dl=[F.normalize(torch.einsum('bj,bkj->bk',F.normalize(d0+o,dim=-1,eps=1e-8),fr),dim=-1,eps=1e-8) for o in outs]
            assert len(dl)==2 and float((dl[1]-p['auxiliary_direction']).abs().max())<1e-5
            g=decode_prediction(p,x,'global_mean')['gaze_xyz_m'].cpu().numpy()
            TE=[eval_target_eye(a.dataset,te.rows[i]) for i in b];T=np.array([t for t,_ in TE]);E=np.array([e for _,e in TE]);gt=T-E
            for k,v in [('d0',x['direction_world'].float().cpu().numpy()),('d1',dl[0].cpu().numpy()),('d2',dl[1].cpu().numpy()),('point',g-E)]:R[k].append(ang(v,gt))
    R={k:np.concatenate(v) for k,v in R.items()}
    return dict(epoch=c['epoch'],n=int(len(R['d0'])),**{k:dict(mean=float(v.mean()),median=float(np.median(v))) for k,v in R.items()},d2_better_than_point=float((R['d2']<R['point']).mean()))
def main():
    mode,seed=sys.argv[1],int(sys.argv[2])
    if mode=='ego':
        a=NS(dataset='EgoBody',fold='wearer10',variant='R8',seed=seed);spec=VARIANTS['R8'];out=run_dir(a)
        assert not (out/'result.json').exists();hist=json.load(open(out/'history.json'));cfg=json.load(open(out/'config.json'))
        sel={s:evaluate(a,spec,s) for s in ['best_3d','best_loss']}
        dirs={s:directions(a,spec,out/(s+'.pt')) for s in ['best_3d','best_loss']}
        write(out/'result.json',dict(status='complete',stop='manual early stop by Mars after epoch %d (2026-11-06); best epochs from the normal selection rules'%hist[-1]['epoch'],
            config=cfg,selections=sel,directions=dirs,epochs=hist[-1]['epoch'],utc=now()))
        print(json.dumps(dict(selections={s:dict(epoch=v['epoch'],d3=v['methods']['global_mean']['distance_3d'],angle=v['methods']['global_mean']['angle']) for s,v in sel.items()},directions=dirs)))
    else:
        a=NS(dataset='GFIE',fold='official',variant='R10',seed=seed);spec=VARIANTS['R10'];out=run_dir(a)
        c=torch.load(out/'best_loss.pt',map_location='cpu',weights_only=False);name=f"interim_best_loss_ep{c['epoch']}"
        shutil.copy(out/'best_loss.pt',out/(name+'.pt'))
        c2=torch.load(out/(name+'.pt'),map_location='cpu',weights_only=False);assert c2['epoch']==c['epoch']
        r=evaluate(a,spec,name);d=directions(a,spec,out/(name+'.pt'))
        res=dict(status='interim (training still running)',selection='best_loss so far',epoch=c['epoch'],epochs_trained=len(json.load(open(out/'history.json'))),
            distance_3d=r['methods']['global_mean']['distance_3d'],angle=r['methods']['global_mean']['angle'],evaluation=r,directions=d,utc=now())
        write(out/'interim_best_loss.json',res);print(json.dumps(dict(epoch=c['epoch'],d3=res['distance_3d'],angle=res['angle'],directions=d)))
if __name__=='__main__':main()
