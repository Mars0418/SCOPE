"""GFIE Rayleigh ray candidates (pool 'rayR', 2026-11-05, Mars) for R8/R9 on the official full-frame split (all 71,779 frames).
Same eye (annotation), initial direction, radial interval, scene scale, candidate cloud (every 6th depth pixel) and depth raster as
the stored GFIE 'all'/'ray' pools (gfie.py); only the ray law changes: theta ~ Rayleigh, sigma = train median d0 error / 1.1774.
Sidecar OUT/inputs/GFIE/official/rayR/<key>.npz (points_rayR, mask_rayR); audit OUT/inputs/GFIE/audit_rayR.jsonl.
python -m experiments.c0500_ray_v1.gfie_rayR prep SHARD NSHARD | finalize"""
import sys,json,time,glob,collections
import numpy as np,cv2
from .common import *
from . import candidates as cand
from . import gfie
from experiments.gfie_c0400_v1 import common as gf
SIDE=gfie.G/'official/rayR'
def one(row,sigma):
    from cvgte.w3_candidate_study import input_mask
    sid=row['sample_id'];rec=dict(sample_id=sid,split=row['split'])
    try:
        with np.load(gfie.CACHE/key(sid)) as z:c={k:z[k] for k in ['eye_xyz','direction_world','distance_interval_m','scene_scale_m']}
        D=gfie.depth_raster(row);vv,uu=np.mgrid[3:gf.H0:6,3:gf.W0:6];zz=D[vv,uu];m=zz>0
        cloud=np.stack([(uu[m]+.5-gf.CX)/gf.FX*zz[m],(vv[m]+.5-gf.CY)/gf.FY*zz[m],zz[m]],-1).astype(np.float32)
        pts,src,meta=cand.ray_select(cloud,c['eye_xyz'].astype(float),c['direction_world'].astype(float),c['distance_interval_m'],float(c['scene_scale_m']),sid,sigma,law='rayleigh')
        Dr=cv2.resize(D,(gf.RW,gf.RH),interpolation=cv2.INTER_NEAREST)
        a=dict(K=np.repeat(gf.KR[None],6,0).astype(np.float32),RT=gf.RT6(),image_hw=np.tile([gf.RH,gf.RW],(6,1)).astype(np.float32),
               depth_m=np.zeros((6,gf.RH,gf.RW),np.float32),depth_valid=np.zeros((6,gf.RH,gf.RW),bool))
        a['depth_m'][0]=Dr;a['depth_valid'][0]=Dr>0
        mk=input_mask(pts,a) if len(pts) else np.zeros(0,bool)
        q=SIDE/key(sid);t=q.with_suffix('.tmp.npz');np.savez(t,points_rayR=pts.astype(np.float32),mask_rayR=mk);t.replace(q)
        rec['rayR']=dict(selected=int(len(pts)),supported=int(mk.sum()),usable=bool(mk.any()));rec['rayR_meta']=meta
    except Exception as e:rec['rayR']=dict(usable=False);rec['error']=repr(e)[:300]
    return rec
if __name__=='__main__':
    st=sys.argv[1];sg=load(gfie.G/'ray_sigma.json');sigma=cand.rayleigh_sigma(sg['median'])
    if st=='prep':
        sh,n=map(int,sys.argv[2:4]);rows=gfie.rows();L=-(-len(rows)//n);mine=rows[sh*L:(sh+1)*L];SIDE.mkdir(parents=True,exist_ok=True)
        part=gfie.G/f'audit_rayR_{sh:02d}.part.jsonl';done=set();t=time.time()
        if part.exists():done={json.loads(l)['sample_id'] for l in open(part)}
        with open(part,'a') as fp:
            for i,r in enumerate(mine):
                if r['sample_id'] in done:continue
                fp.write(json.dumps(one(r,sigma))+'\n');fp.flush()
                if i%1000==0:print('rayR',sh,i,len(mine),round(time.time()-t),flush=True)
        recs=[json.loads(l) for l in open(part)];assert len(recs)==len(mine)==len({r['sample_id'] for r in recs})
        with open(gfie.G/f'audit_rayR_{sh:02d}.jsonl','w') as fp:
            for r in recs:fp.write(json.dumps(r)+'\n')
        print('RAYR_DONE',sh,len(recs),'usable',sum(r['rayR']['usable'] for r in recs),'errors',sum('error' in r for r in recs),round(time.time()-t),flush=True)
    elif st=='finalize':
        recs=[json.loads(l) for f in sorted(glob.glob(str(gfie.G/'audit_rayR_[0-9][0-9].jsonl'))) for l in open(f)]
        assert len(recs)==sum(gfie.COUNTS.values()) and len({r['sample_id'] for r in recs})==len(recs)
        with open(gfie.G/'audit_rayR.jsonl','w') as fp:
            for r in recs:fp.write(json.dumps(r)+'\n')
        s=dict(total=len(recs),usable={k:sum(r['rayR']['usable'] for r in recs if r['split']==k) for k in gfie.COUNTS},errors=sum('error' in r for r in recs),
            sigma_rayleigh_deg=sigma,law='rayleigh',utc=now())
        from .data import Dataset
        for v in ['R8','R9']:
            for sp in ['train','val']:
                d=Dataset('GFIE','official',VARIANTS[v],sp);ix=d.usable_indices();x,y,_=d.batch(ix[:8],'cpu')
                assert x['query_xyz_m'].shape[1]<=400 and bool(x['query_mask'].any(-1).all());s.setdefault('loader_check',{})[f'{v}_{sp}_usable']=int(len(ix))
        write(gfie.G/'prepared_rayR.json',s);print(json.dumps(s,indent=1))
