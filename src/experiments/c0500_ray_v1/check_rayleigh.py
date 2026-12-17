"""Half-normal vs Rayleigh ray law (no training). GFIE: all 6,281 test frames; EgoBody: 300 prepared test frames.
Per law: selected-point density per solid-angle ring relative to uniform-in-90deg, coverage = nearest candidate to the GT
target (cm; share within 5/10/20 cm) and its angle to the GT direction. Checks the default (halfnormal) call reproduces the
stored GFIE ray candidates. Also re-checks R6 == pre-ramp model and runs R6r (ramp + 3x3 edge) forward/backward.
python -m experiments.c0500_ray_v1.check_rayleigh"""
import json,math,importlib.util,sys
from multiprocessing import Pool
import numpy as np
from .common import *
from . import candidates as cand
B=[0,5,10,15,30,60,90]
def cap(t):return 1-math.cos(math.radians(t))
def ang(u,v):return np.degrees(np.arccos(np.clip((u@v)/np.linalg.norm(u,axis=-1)/np.linalg.norm(v),-1,1)))
_S={}
def one(args):
    name,sid=args
    if name=='GFIE':
        from . import gfie;from experiments.gfie_c0400_v1 import common as gf
        r=_S['rows'][sid];c=np.load(gfie.CACHE/key(sid));D=gfie.depth_raster(r)
        vv,uu=np.mgrid[3:gf.H0:6,3:gf.W0:6];z=D[vv,uu];m=z>0
        cloud=np.stack([(uu[m]+.5-gf.CX)/gf.FX*z[m],(vv[m]+.5-gf.CY)/gf.FY*z[m],z[m]],-1).astype(np.float32)
    else:
        from . import egobody as eb
        r=_S['rows'][sid];c=np.load(eb.CACHE/key(sid));_,cloud=eb.clouds(r)
    T=np.asarray(r['target_cm'],float);E=c['eye_xyz'].astype(float);d=c['direction_world'].astype(float);iv=c['distance_interval_m'];S=float(c['scene_scale_m'])
    out={}
    for law,s in [('halfnormal',_S[name]['hn']),('rayleigh',_S[name]['rl'])]:
        pts,_,_=cand.ray_select(cloud,E,d,iv,S,sid,s,law=law)
        out[law]=dict(th=np.histogram(ang(pts-E,d),B)[0].tolist(),near_cm=float(np.linalg.norm(pts-T,axis=1).min()),near_deg=float(ang(pts-E,T-E).min()),n=len(pts))
        if law=='halfnormal':out['same_as_stored']=bool(np.array_equal(pts,c['points_ray']))
    return out
def summarise(recs):
    res={}
    for law in ['halfnormal','rayleigh']:
        h=np.sum([r[law]['th'] for r in recs],0);tot=h.sum();nc=np.array([r[law]['near_cm'] for r in recs]);nd=np.array([r[law]['near_deg'] for r in recs])
        res[law]=dict(density_vs_uniform={f'{B[i]}-{B[i+1]}':round(float(h[i]/tot/((cap(B[i+1])-cap(B[i]))/cap(90))),2) for i in range(len(B)-1)},
            share_of_points={f'{B[i]}-{B[i+1]}':round(float(h[i]/tot),4) for i in range(len(B)-1)},
            nearest_cm_mean=float(nc.mean()),nearest_cm_median=float(np.median(nc)),within_5cm=float((nc<=5).mean()),within_10cm=float((nc<=10).mean()),
            within_20cm=float((nc<=20).mean()),nearest_deg_mean=float(nd.mean()),selected_mean=float(np.mean([r[law]['n'] for r in recs])))
    res['halfnormal_reproduces_stored']=int(sum(r['same_as_stored'] for r in recs));res['frames']=len(recs);return res
def model_checks():
    import torch
    from .data import Dataset
    from . import model as new
    p=OUT/'source_backup_20261103T1130/model.before_ramp_20261105.py'
    spec=importlib.util.spec_from_file_location('experiments.c0500_ray_v1.model_old',p);old=importlib.util.module_from_spec(spec);sys.modules[spec.name]=old;spec.loader.exec_module(old)
    d=Dataset('GFIE','official',VARIANTS['R6'],'test',labels=False);idx=d.usable_indices()
    ck=torch.load(OUT/'runs/GFIE/official/R6/seed42/best_loss.pt',map_location='cpu',weights_only=False)['state_dict']
    a,_=new.build(VARIANTS['R6'],42);b,_=old.build(VARIANTS['R6'],42);a.load_state_dict(ck);b.load_state_dict(ck);a.eval();b.eval();diff=0.
    with torch.no_grad():
        for s in [0,8,16]:
            x,_,_=d.batch(idx[s:s+8],'cpu');pa,pb=a(x),b(x);diff=max(diff,float((pa['gaze_xyz_m']-pb['gaze_xyz_m']).abs().max()),float((pa['log_probabilities']-pb['log_probabilities']).abs().max()))
    m,cfg=new.build(VARIANTS['R6r'],42);m.train();x,_,_=d.batch(idx[:8],'cpu');p=m(x);(p['log_probabilities'].exp()*p['log_probabilities']).sum().backward()
    return dict(R6_regression_max_abs_diff=diff,R6r_config=dict(visibility_ramp=cfg.get('visibility_ramp'),visibility_edge=cfg.get('visibility_edge')),
        R6r_backward_finite=all(q.grad is None or bool(torch.isfinite(q.grad).all()) for q in m.parameters()))
def main():
    out=dict(model=model_checks());print(json.dumps(out['model']),flush=True);assert out['model']['R6_regression_max_abs_diff']==0.
    from . import gfie,egobody as eb
    g=load(OUT/'inputs/GFIE/ray_sigma.json');e=load(eb.G/'ray_sigma.json')
    _S['GFIE']=dict(hn=g['sigma_deg'],rl=cand.rayleigh_sigma(g['median']));_S['EgoBody']=dict(hn=e['sigma_deg'],rl=cand.rayleigh_sigma(e['median']))
    rows={r['sample_id']:r for r in gfie.rows() if r['split']=='test'}
    erows=[r for r in eb.rows() if r['split']=='test' and (eb.CACHE/key(r['sample_id'])).exists()][::25][:300]
    _S['rows']=dict(rows,**{r['sample_id']:r for r in erows})
    with Pool(4) as p:
        gr=p.map(one,[('GFIE',s) for s in rows],chunksize=16);er=p.map(one,[('EgoBody',r['sample_id']) for r in erows],chunksize=4)
    out['GFIE']=dict(summarise(gr),sigma_halfnormal_deg=_S['GFIE']['hn'],sigma_rayleigh_deg=_S['GFIE']['rl'])
    out['EgoBody_sample']=dict(summarise(er),sigma_halfnormal_deg=_S['EgoBody']['hn'],sigma_rayleigh_deg=_S['EgoBody']['rl'])
    write(OUT/'diag_rayleigh.json',dict(out,utc=now()));print(json.dumps(out,indent=1))
if __name__=='__main__':main()
