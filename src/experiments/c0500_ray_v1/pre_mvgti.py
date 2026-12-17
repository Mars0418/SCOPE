"""MVGTi preflight (CPU): R7 / R7_noint / R6 / R7_noocc forward+backward through train.base_loss on one batch per fold;
GT coverage of the half-normal ray pool, E_input (MVGTi) vs E_ref (MVGT): share of test samples whose nearest supported
candidate is within 5 / 25 cm (raw MVGT units) of the GT target, plus sigma per fold. python -m experiments.c0500_ray_v1.pre_mvgti"""
import json,numpy as np,torch
from .common import *
from .data import Dataset,cache,usable,eval_target_eye,rows
from .train import build,base_loss
res={}
for v in ['R7','R7_noint','R6','R7_noocc']:
    for f in FOLDS:
        d=Dataset('MVGTi',f,VARIANTS[v],'train');x,y,_=d.batch(d.usable_indices()[:8],'cpu')
        m,_=build(VARIANTS[v],42);m.train();p=m(x);l,det=base_loss(VARIANTS[v],1.)(p,y,x,d.spec['direction_weight']);l.backward()
        fin=all(q.grad is None or bool(torch.isfinite(q.grad).all()) for q in m.parameters());assert fin and torch.isfinite(l)
        res[f'{v}_{f}_loss']=float(l)
cov={}
for ds_ in ['MVGT','MVGTi']:
    sg=load(OUT/'inputs'/ds_/'ray_sigma.json')
    for f in FOLDS:
        dd=[]
        for r in rows(ds_,f):
            if r['split']!='test' or not usable(ds_,f,'ray',r['sample_id'])[0]:continue
            t,_=eval_target_eye(ds_,r)
            if t is None:continue
            c=cache(ds_,f,r['sample_id']);P=c['points_ray'][c['mask_ray']]
            dd.append(float(np.linalg.norm(P-t,axis=1).min()))
        dd=np.array(dd);cov[f'{ds_}_{f}']=dict(sigma_deg=sg[f]['sigma_deg'],test_n=len(dd),within5=float((dd<=5).mean()),within25=float((dd<=25).mean()),median_nearest=float(np.median(dd)))
write(OUT/'inputs/MVGTi/preflight.json',dict(losses=res,coverage=cov,utc=now()));print(json.dumps(dict(losses=res,coverage=cov),indent=1))
