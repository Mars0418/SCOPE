"""R0-it-theta test-set direction angles (d0, d1=ray_round1, d2=auxiliary, output point global_mean) for best_loss/best_3d. Inference only.
python -m experiments.c0500_ray_v1.dirs_it SEED"""
import sys,json,numpy as np,torch
from types import SimpleNamespace as NS
from .common import *
from .data import Dataset,eval_target_eye
from .train import build,run_dir,decode_prediction
from .finish_eval import ang
seed=int(sys.argv[1]);a=NS(dataset='GFIE',fold='official',variant='R0-it-theta',seed=seed);spec=VARIANTS['R0-it-theta'];out=run_dir(a);res={}
for sel in ['best_loss','best_3d']:
    c=torch.load(out/(sel+'.pt'),map_location='cpu',weights_only=False);m,_=build(spec,seed);m.load_state_dict(c['state_dict']);m.cuda().eval()
    te=Dataset('GFIE','official',spec,'test',labels=False);ix=te.usable_indices();R={k:[] for k in ['d0','d1','d2','point']}
    with torch.inference_mode():
        for s in range(0,len(ix),8):
            b=ix[s:s+8];x,_,_=te.batch(b,'cuda');p=m(x);g=decode_prediction(p,x,'global_mean')['gaze_xyz_m'].cpu().numpy()
            TE=[eval_target_eye('GFIE',te.rows[i]) for i in b];T=np.array([t for t,_ in TE]);E=np.array([e for _,e in TE]);gt=T-E
            for k,v in [('d0',x['direction_world'].float().cpu().numpy()),('d1',p['ray_round1'].cpu().numpy()),('d2',p['auxiliary_direction'].cpu().numpy()),('point',g-E)]:R[k].append(ang(v,gt))
    R={k:np.concatenate(v) for k,v in R.items()}
    res[sel]=dict(epoch=c['epoch'],n=int(len(R['d0'])),**{k:dict(mean=float(v.mean()),median=float(np.median(v))) for k,v in R.items()},d2_better_than_point=float((R['d2']<R['point']).mean()))
write(out/'test_directions.json',dict(res,utc=now()));print(json.dumps(res))
