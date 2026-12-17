"""Batch-2 ray candidates for MVGT, built on the E_ref caches from prepare_mvgt (same eye, direction, interval, scale).
sigma per fold = median train-split angle(direction, T-E_ref)/0.6745 (half-normal median); train labels only.
python -m experiments.c0500_ray_v1.prepare_ray sigma | prep SHARD NSHARD NPROC | finalize"""
import sys,json,time,collections
import numpy as np
from multiprocessing import Pool
from cvgte import direction_swap_experiment as ds
from cvgte.w3_candidate_study import input_mask
from . import candidates as cand
from .common import *
import os
EIN=os.environ.get('EYE')=='input'
D=OUT/('inputs/MVGTi' if EIN else 'inputs/MVGT')
def unit(v):v=np.asarray(v,float);return v/np.linalg.norm(v)
def sigma():
    lab={json.loads(l)['sample_id']:json.loads(l) for l in open(ds.V2/'evaluation_only.jsonl')}
    aud={json.loads(l)['sample_id']:json.loads(l) for l in open(D/'audit.jsonl')}
    out={}
    for f in FOLDS:
        a=[]
        for sid,r in aud.items():
            x=r.get('folds',{}).get(f)
            if not r['usable'] or not x or x['split']!='train':continue
            t=ds.valid_point(lab[sid].get('target_3d',{}))
            with np.load(D/f/'cache'/key(sid)) as z:d=z['direction_world'];ein=z['eye_xyz'].astype(float)
            e=ein if EIN else ds.valid_point(lab[sid].get('eye_3d',{}))   # E_input: error measured from the model's eye
            if t is None or e is None:continue
            a.append(np.degrees(np.arccos(np.clip(unit(d)@unit(t-e),-1,1))))
        a=np.array(a);out[f]=dict(n=len(a),median=float(np.median(a)),p90=float(np.percentile(a,90)),p99=float(np.percentile(a,99)),
            sigma_deg=float(np.median(a)/.6745),split='train only')
    write(D/'ray_sigma.json',dict(out,config=cand.RAY,utc=now()));print(json.dumps(out,indent=1))
_S={}
def prep(sid):
    rec=dict(sample_id=sid,folds={})
    try:
        row=_S['rows'][sid]
        with np.load(row['cache_path']) as z:a={k:z[k] for k in ['K','RT','image_hw','depth_m','depth_valid','proposal_cloud']}
        for f in FOLDS:
            p=D/f/'cache'/key(sid)
            if not p.exists():continue
            with np.load(p) as z:eye=z['eye_xyz'].astype(float);d=z['direction_world'];iv=z['distance_interval_m'];sc=float(z['scene_scale_m'])
            pts,src,meta=cand.ray_select(a['proposal_cloud'],eye,d,iv,sc,sid,_S['sigma'][f]['sigma_deg'])
            m=input_mask(pts,a) if len(pts) else np.zeros(0,bool)
            q=D/f/'ray'/key(sid);q.parent.mkdir(parents=True,exist_ok=True);np.savez(q,points_ray=pts.astype(np.float32),mask_ray=m,ids_ray=src)
            rec['folds'][f]=dict(meta,supported=int(m.sum()),usable=bool(m.any()))
    except Exception as e:rec['error']=repr(e)[:300]
    return rec
if __name__=='__main__':
    st=sys.argv[1]
    if st=='sigma':sigma()
    elif st=='prep':
        sh,n,npr=map(int,sys.argv[2:5])
        aud=[json.loads(l) for l in open(D/'audit.jsonl')];sids=sorted(r['sample_id'] for r in aud if r['usable'])[sh::n]
        _S['rows']={r['sample_id']:r for r in ds.shard_rows()};_S['sigma']=load(D/'ray_sigma.json');t=time.time()
        with Pool(npr) as p:recs=p.map(prep,sids,chunksize=2)
        with open(D/f'audit_ray_{sh:02d}.jsonl','w') as fp:
            for r in recs:fp.write(json.dumps(r)+'\n')
        print('shard',sh,len(recs),'errors',sum('error' in r for r in recs),round(time.time()-t),flush=True)
    elif st=='finalize':
        import glob
        recs=[json.loads(l) for f in sorted(glob.glob(str(D/'audit_ray_*.jsonl'))) for l in open(f)]
        with open(D/'audit_ray.jsonl','w') as fp:
            for r in recs:fp.write(json.dumps(r)+'\n')
        h=np.zeros(7)
        for r in recs:
            for x in r['folds'].values():h+=x['selected_histogram']
        s=dict(samples=len(recs),errors=sum('error' in r for r in recs),selected_angle_histogram=dict(zip(['0-5','5-10','10-15','15-30','30-60','60-90','90-180'],(h/h.sum()).round(4).tolist())),
            selected_median=float(np.median([x['selected'] for r in recs for x in r['folds'].values()])),utc=now())
        write(D/'prepared_ray.json',s);print(json.dumps(s,indent=1))
