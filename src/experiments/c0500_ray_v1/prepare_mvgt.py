"""MVGT inputs with the dataset triangulated eye E_ref (Annotations triangulate_3d eye). Everything eye-dependent is rebuilt:
scene scale, radial interval (eye->cloud P95, same rule as GFIE), W1 direction (fuse_views), head condition/local frame,
both candidate pools. Samples without a valid E_ref are recorded as unusable with reason 'no_dataset_eye' (not silently dropped).
Run: python -m experiments.c0500_ray_v1.prepare_mvgt prep SHARD NSHARD | finalize"""
import sys,json,time,collections
import numpy as np
from multiprocessing import Pool
from cvgte import direction_swap_experiment as ds,w_series as w1,factorial_inputs as fi
from cvgte.geometry import scene_scale
from cvgte.w3_candidate_study import input_mask
from . import candidates as cand
from .common import *
import os
EIN=os.environ.get('EYE')=='input'   # 2026-11-07 (Mars): E_input variant -> inputs/MVGTi
D=OUT/('inputs/MVGTi' if EIN else 'inputs/MVGT')
POOLS=[] if EIN else ['all','visible']
_G={}
def init():
    _G['eref']={json.loads(l)['sample_id']:ds.valid_point(json.loads(l).get('eye_3d',{})) for l in open(ds.V2/'evaluation_only.jsonl')}
    _G['raw']=w1.raw_table();_G['r0']={f:w1.protocol(f)['r0'] for f in FOLDS}
    _G['member']={f:{r['sample_id']:r['split'] for r in ds.rows_for(f)} for f in FOLDS}
def prep(row):
    sid=row['sample_id'];rec=dict(sample_id=sid,scene=row['scene'],usable=False,reason=None,eye_source='E_input: RetinaFace mid-eye / head-box (.5,.4) fallback' if EIN else 'MVGT triangulate_3d eye (E_ref)')
    try:
        with np.load(row['cache_path']) as z:a={k:z[k] for k in ['K','RT','image_hw','depth_m','depth_valid','proposal_cloud','eye_xyz_m']}
        if EIN:
            eye=a['eye_xyz_m'].astype(float)
            if not np.isfinite(eye).all():rec['reason']='invalid_input_eye';return rec
        else:
            eye=_G['eref'].get(sid)
            if eye is None:rec['reason']='no_dataset_eye';return rec
            eye=np.asarray(eye,float)
        scale=scene_scale(eye,a['RT'])
        dist=np.linalg.norm(a['proposal_cloud'].astype(float)-eye,axis=1)
        interval=np.array([.03*scale,float(np.percentile(dist,95))],np.float32)
        ids,vinfo=cand.pools(a['proposal_cloud'],eye,interval,scale) if POOLS else ({},dict(pool=0,visible=0))
        with np.load(row['feature_cache_path']) as z:gat,head=z['camera_directions_gat'],z['head_available']
        norms=np.linalg.norm(_G['raw'][sid]['raw'],axis=1)
        rec.update(scale=scale,interval=interval.tolist(),**vinfo,folds={})
        for f in FOLDS:
            if sid not in _G['member'][f]:continue
            direction,views,_=w1.fuse_views(row['views'],gat,head,a['RT'],eye,norms,_G['r0'][f])
            cond=fi.head_condition(row,eye.astype(np.float32),direction,a['RT'],views)
            out=dict(cond,scene_scale_m=np.float32(scale),distance_interval_m=interval,direction_world=np.asarray(direction,np.float32))
            fr={}
            for pool in POOLS:
                pts,src,meta=cand.select(a['proposal_cloud'],ids[pool],eye,direction,interval,scale,sid)
                m=input_mask(pts,a) if len(pts) else np.zeros(0,bool)
                out[f'points_{pool}']=pts.astype(np.float32);out[f'mask_{pool}']=m;out[f'ids_{pool}']=src
                fr[pool]=dict(selected=int(len(pts)),supported=int(m.sum()),usable=bool(m.any()))
            p=D/f/'cache'/key(sid);p.parent.mkdir(parents=True,exist_ok=True);np.savez(p,**out)
            rec['folds'][f]=dict(split=_G['member'][f][sid],**fr)
        rec.update(usable=True)
    except Exception as e:rec['reason']='error: '+repr(e)[:300]
    return rec
if __name__=='__main__':
    stage=sys.argv[1];rows=sorted({r['sample_id']:r for r in ds.shard_rows()}.values(),key=lambda r:r['sample_id'])
    assert len(rows)==2150
    if stage=='prep':
        shard,n=int(sys.argv[2]),int(sys.argv[3]);mine=rows[shard::n];t=time.time()
        with Pool(int(sys.argv[4]) if len(sys.argv)>4 else 8,initializer=init) as p:recs=p.map(prep,mine,chunksize=4)
        D.mkdir(parents=True,exist_ok=True)
        with open(D/f'audit_{shard:02d}.jsonl','w') as fp:
            for r in recs:fp.write(json.dumps(r)+'\n')
        print('shard',shard,len(recs),'usable',sum(r['usable'] for r in recs),round(time.time()-t),'s',flush=True)
    elif stage=='finalize':
        import glob
        recs=[json.loads(l) for f in sorted(glob.glob(str(D/'audit_*.jsonl'))) for l in open(f)]
        assert len(recs)==2150 and len({r['sample_id'] for r in recs})==2150
        with open(D/'audit.jsonl','w') as fp:
            for r in recs:fp.write(json.dumps(r)+'\n')
        s=dict(total=len(recs),usable=sum(r['usable'] for r in recs),reasons=dict(collections.Counter(r['reason'] for r in recs if not r['usable'])),
            visible_fraction_median=float(np.median([r['visible']/max(r['pool'],1) for r in recs if r['usable']])),visibility=VISIBILITY,utc=now())
        for f in FOLDS:
            c=collections.Counter()
            for r in recs:
                x=r.get('folds',{}).get(f)
                if x:
                    for pool in POOLS:c[(x['split'],pool,x[pool]['usable'])]+=1
            s[f]={'/'.join(map(str,k)):v for k,v in sorted(c.items())}
        write(D/'prepared.json',s);print(json.dumps(s,indent=1))
