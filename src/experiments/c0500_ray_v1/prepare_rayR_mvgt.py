"""MVGT Rayleigh ray candidates (pool 'rayR', 2026-11-05, Mars) for R8 on the 4-fold leave-one-scene-out protocol.
Built on the E_ref caches of prepare_mvgt (same eye, W1 direction, radial interval, scene scale, Pi3X proposal cloud and depth
rasters) exactly like prepare_ray.py; only the ray law changes: theta ~ Rayleigh, sigma = median train-scene d0 error of THAT
fold / 1.1774 (medians from inputs/MVGT/ray_sigma.json, train split of the fold only).
Sidecar OUT/inputs/MVGT/<fold>/rayR/<key>.npz (points_rayR, mask_rayR); audit OUT/inputs/MVGT/audit_rayR.jsonl.
python -m experiments.c0500_ray_v1.prepare_rayR_mvgt prep SHARD NSHARD | finalize"""
import sys,json,time,glob
import numpy as np
from cvgte import direction_swap_experiment as ds
from cvgte.w3_candidate_study import input_mask
from . import candidates as cand
from .common import *
D=OUT/'inputs/MVGT'
def sigmas():
    j=load(D/'ray_sigma.json');return {f:cand.rayleigh_sigma(j[f]['median']) for f in FOLDS}
def one(row,sg):
    sid=row['sample_id'];rec=dict(sample_id=sid,folds={})
    try:
        with np.load(row['cache_path']) as z:a={k:z[k] for k in ['K','RT','image_hw','depth_m','depth_valid','proposal_cloud']}
        for f in FOLDS:
            p=D/f/'cache'/key(sid)
            if not p.exists():continue
            with np.load(p) as z:eye=z['eye_xyz'].astype(float);d=z['direction_world'];iv=z['distance_interval_m'];sc=float(z['scene_scale_m'])
            pts,src,meta=cand.ray_select(a['proposal_cloud'],eye,d,iv,sc,sid,sg[f],law='rayleigh')
            m=input_mask(pts,a) if len(pts) else np.zeros(0,bool)
            q=D/f/'rayR'/key(sid);q.parent.mkdir(parents=True,exist_ok=True);t=q.with_suffix('.tmp.npz');np.savez(t,points_rayR=pts.astype(np.float32),mask_rayR=m,ids_rayR=src);t.replace(q)
            rec['folds'][f]=dict(selected=int(len(pts)),supported=int(m.sum()),usable=bool(m.any()),sigma_deg=sg[f],law='rayleigh',histogram=meta.get('selected_histogram'))
    except Exception as e:rec['error']=repr(e)[:300]
    return rec
if __name__=='__main__':
    st=sys.argv[1]
    if st=='prep':
        sh,n=map(int,sys.argv[2:4]);sg=sigmas()
        aud=[json.loads(l) for l in open(D/'audit.jsonl')];sids=set(sorted(r['sample_id'] for r in aud if r['usable'])[sh::n])
        rows=[r for r in {r['sample_id']:r for r in ds.shard_rows()}.values() if r['sample_id'] in sids];t=time.time()
        recs=[one(r,sg) for r in rows]
        with open(D/f'audit_rayR_{sh:02d}.jsonl','w') as fp:
            for r in recs:fp.write(json.dumps(r)+'\n')
        print('RAYR_DONE',sh,len(recs),'errors',sum('error' in r for r in recs),round(time.time()-t),flush=True)
    elif st=='finalize':
        recs=[json.loads(l) for f in sorted(glob.glob(str(D/'audit_rayR_[0-9][0-9].jsonl'))) for l in open(f)]
        usable={r['sample_id'] for r in map(json.loads,open(D/'audit.jsonl')) if r['usable']}
        assert {r['sample_id'] for r in recs}==usable and len(recs)==len(usable)
        with open(D/'audit_rayR.jsonl','w') as fp:
            for r in recs:fp.write(json.dumps(r)+'\n')
        s=dict(samples=len(recs),errors=sum('error' in r for r in recs),sigma_rayleigh_deg=sigmas(),
               usable_per_fold={f:sum(bool(r['folds'].get(f,{}).get('usable')) for r in recs) for f in FOLDS},utc=now())
        from .data import Dataset
        for f in FOLDS:
            for sp in ['train','val']:
                d=Dataset('MVGT',f,VARIANTS['R8'],sp);ix=d.usable_indices();x,y,_=d.batch(ix[:8],'cpu')
                assert bool(x['query_mask'].any(-1).all());s.setdefault('loader_check',{})[f'{f}_{sp}_usable']=int(len(ix))
        write(D/'prepared_rayR.json',s);print(json.dumps(s,indent=1))
