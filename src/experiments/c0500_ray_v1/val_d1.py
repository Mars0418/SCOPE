"""R0-it-theta: validation angles of d0, d1 (round-1 direction), d2 (aux) and the output point, from last.pt and best_loss.pt. Inference only."""
import json,numpy as np,torch
from .common import *
from .data import Dataset
from .train import build,run_dir
from types import SimpleNamespace as NS
def ang(a,b):
    a=a/np.linalg.norm(a,axis=-1,keepdims=True);b=b/np.linalg.norm(b,axis=-1,keepdims=True)
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(a,b),axis=-1),(a*b).sum(-1)))
res=[]
for s in [42,43]:
    for sel in ['best_loss','last']:
        a=NS(dataset='GFIE',fold='official',variant='R0-it-theta',seed=s);spec=VARIANTS['R0-it-theta']
        c=torch.load(run_dir(a)/(sel+'.pt'),map_location='cpu',weights_only=False);m,_=build(spec,s);m.load_state_dict(c['state_dict']);m.cuda().eval()
        va=Dataset('GFIE','official',spec,'val');ix=va.usable_indices();R={k:[] for k in ['d0','d1','d2','point']}
        with torch.inference_mode():
            for i in range(0,len(ix),8):
                x,y,_=va.batch(ix[i:i+8],'cuda');p=m(x);gt=(y['target_xyz']-x['eye_xyz']).cpu().numpy()
                for k,v in [('d0',x['direction_world'].float()),('d1',p['ray_round1']),('d2',p['auxiliary_direction']),('point',p['gaze_xyz_m']-x['eye_xyz'])]:R[k].append(ang(v.cpu().numpy(),gt))
        R={k:np.concatenate(v) for k,v in R.items()}
        r=dict(seed=s,selection=sel,epoch=c['epoch'],**{k:[float(v.mean()),float(np.median(v))] for k,v in R.items()})
        res.append(r);print(json.dumps(r),flush=True)
write(OUT/'diag_r0it_val_d1.json',dict(runs=res,utc=now()))
