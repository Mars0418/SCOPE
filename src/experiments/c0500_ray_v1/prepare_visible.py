"""R2 candidates for GFIEft (2026-11-02, batch 2 item 3): the R0 WSE400 rule (same angular-density WSE, sigma 15 deg, budget 400,
same per-frame seed) applied to the first-visible pool only (eye-centred z-buffer: 1 deg cone, 3rd-nearest occluder depth, points more
than 2%S behind it dropped; candidates.visible_ids). Same cloud, eye, interval and GFIE-finetuned direction as the R0-ft cache; nothing
else changes. Writes OUT/inputs/GFIEft/official/visible/<key>.npz (points_visible, mask_visible) and audit_visible_XX.jsonl.
Stats (labels used ONLY for the statistics, never written into inputs): pool removal fraction, fraction of the R0 WSE400 candidates
that are not first-visible, nearest supported candidate to GT for R0 and R2. Also checks that recomputing R0 reproduces the cache.
python -m experiments.c0500_ray_v1.prepare_visible prep SHARD NSHARD NPROC | finalize"""
import sys,json,time,glob,collections
import numpy as np
from .common import *
from . import gfie,gfie_ft,candidates as cand
from experiments.gfie_c0400_v1 import common as gf
FT=gfie_ft.FT;SIDE=FT/'official/visible';_R0={}

def one(row):
    from cvgte.w3_candidate_study import input_mask
    sid=row['sample_id'];rec=dict(sample_id=sid,split=row['split'])
    try:
        cp=FT/'official/cache'/key(sid)
        if not cp.exists():rec['reason']='no_r0_cache';return rec
        with np.load(cp) as z:c={k:z[k] for k in ['eye_xyz','scene_scale_m','distance_interval_m','direction_world','points_all','mask_all']}
        D=gfie.depth_raster(row);eye=np.asarray(row['eye_cm'],float);S=float(np.linalg.norm(eye))
        vv,uu=np.mgrid[3:gf.H0:6,3:gf.W0:6];z=D[vv,uu];m=z>0
        cloud=np.stack([(uu[m]+.5-gf.CX)/gf.FX*z[m],(vv[m]+.5-gf.CY)/gf.FY*z[m],z[m]],-1).astype(np.float32)
        interval=c['distance_interval_m']
        from cvgte import w_series as w1
        raw=np.load(gfie.feat_path(sid))['gat_raw'].astype(float);u=lambda v:v/np.linalg.norm(v)   # float64 direction exactly as gfie.prep
        direction,_,_=w1.fuse_views(gf.views6(row),u(raw)[None],np.array([True]+[False]*5),gf.RT6(),eye,np.array([np.linalg.norm(raw)]),_R0['r0'])
        assert np.degrees(np.arccos(np.clip(u(direction)@u(c['direction_world'].astype(float)),-1,1)))<1e-3
        assert np.allclose(c['eye_xyz'],eye,atol=1e-4) and abs(float(c['scene_scale_m'])-S)<1e-3
        ids=cand.in_interval(cloud,eye,interval);vis,info=cand.visible_ids(cloud,eye,S,ids)
        p0,_,_=cand.select(cloud,ids,eye,direction,interval,S,sid);match=bool(np.array_equal(p0,c['points_all']))
        overlap=len(set(map(tuple,p0.tolist()))&set(map(tuple,c['points_all'].tolist())))
        lut={tuple(q):j for j,q in enumerate(cloud.tolist())};s0=np.array([lut[tuple(q)] for q in c['points_all'].tolist()],int)   # cached R0 candidates
        Dr=cv2.resize(D,(gf.RW,gf.RH),interpolation=cv2.INTER_NEAREST)
        a=dict(K=np.repeat(gf.KR[None],6,0).astype(np.float32),RT=gf.RT6(),image_hw=np.tile([gf.RH,gf.RW],(6,1)).astype(np.float32),
               depth_m=np.zeros((6,gf.RH,gf.RW),np.float32),depth_valid=np.zeros((6,gf.RH,gf.RW),bool));a['depth_m'][0]=Dr;a['depth_valid'][0]=Dr>0
        pts,src,_=cand.select(cloud,vis,eye,direction,interval,S,sid) if len(vis) else (np.zeros((0,3),np.float32),vis,None)
        mk=input_mask(pts,a) if len(pts) else np.zeros(0,bool)
        SIDE.mkdir(parents=True,exist_ok=True);tmp=SIDE/(key(sid)[:-4]+'.tmp.npz');np.savez(tmp,points_visible=pts.astype(np.float32),mask_visible=mk);tmp.replace(SIDE/key(sid))
        T=np.asarray(row['target_cm'],float);vset=np.zeros(len(cloud),bool);vset[vis]=True
        near=lambda P,M:float(np.linalg.norm(P[M]-T,axis=1).min()) if M.any() else None
        rec.update(visible=dict(selected=int(len(pts)),supported=int(mk.sum()),usable=bool(mk.any())),
            stats=dict(pool_all=int(len(ids)),pool_visible=int(len(vis)),pool_removed_fraction=float(1-len(vis)/max(1,len(ids))),
                r0_selected=int(len(s0)),r0_removed=int((~vset[s0]).sum()),r0_removed_fraction=float((~vset[s0]).mean()) if len(s0) else None,
                r0_reproduced=match,r0_recompute_overlap=int(overlap),nearest_r0_cm=near(c['points_all'],c['mask_all']),nearest_r2_cm=near(pts,mk)))
    except Exception as e:rec['reason']='error: '+repr(e)[:300]
    return rec
import cv2
def prep(sh,n,npr):
    from multiprocessing import Pool
    gfie_ft.patch();_R0.update(load(FT/'r0.json'));R=gfie.rows()[sh::n];t=time.time()
    with Pool(npr) as p:recs=p.map(one,R,chunksize=8)
    with open(FT/f'audit_visible_{sh:02d}.jsonl','w') as fp:
        for r in recs:fp.write(json.dumps(r)+'\n')
    print('shard',sh,len(recs),'ok',sum('visible' in r for r in recs),round(time.time()-t),flush=True)
def finalize():
    recs=[json.loads(l) for f in sorted(glob.glob(str(FT/'audit_visible_[0-9]*.jsonl'))) for l in open(f)]
    assert len(recs)==sum(gfie.COUNTS.values()) and len({r['sample_id'] for r in recs})==len(recs)
    base={json.loads(l)['sample_id']:json.loads(l) for l in open(FT/'audit.jsonl')}
    with open(FT/'audit_visible.jsonl','w') as fp:
        for r in recs:
            if 'visible' in r:fp.write(json.dumps(dict(sample_id=r['sample_id'],visible=r['visible']))+'\n')
    out=dict(frames=len(recs),failed=dict(collections.Counter(r.get('reason') for r in recs if 'visible' not in r)),per_split={},utc=now(),
        rule=dict(visibility=VISIBILITY,budget=BUDGET,wse='same as R0 (sampling.select, per-frame seed)',direction='GFIE-finetuned GaT (same as R0-ft)'))
    for sp in gfie.COUNTS:
        rs=[r for r in recs if r['split']==sp and 'visible' in r and base[r['sample_id']]['usable']];S=[r['stats'] for r in rs]
        f=lambda k:np.array([s[k] for s in S if s[k] is not None],float)
        both=[s for s in S if s['nearest_r0_cm'] is not None and s['nearest_r2_cm'] is not None]
        d0=np.array([s['nearest_r0_cm'] for s in both]);d2=np.array([s['nearest_r2_cm'] for s in both])
        out['per_split'][sp]=dict(frames=len(rs),usable_r0=sum(base[r['sample_id']]['all']['usable'] for r in rs),usable_r2=sum(r['visible']['usable'] for r in rs),
            r0_reproduced=int(sum(s['r0_reproduced'] for s in S)),r0_recompute_overlap_mean=float(np.mean([s['r0_recompute_overlap'] for s in S])),
            pool_removed_fraction_mean=float(f('pool_removed_fraction').mean()),r0_wse400_removed_fraction_mean=float(f('r0_removed_fraction').mean()),
            r0_wse400_removed_fraction_median=float(np.median(f('r0_removed_fraction'))),r2_selected_mean=float(np.mean([r['visible']['selected'] for r in rs])),
            r2_supported_mean=float(np.mean([r['visible']['supported'] for r in rs])),
            nearest_to_gt_cm=dict(n=len(both),r0_mean=float(d0.mean()),r0_median=float(np.median(d0)),r2_mean=float(d2.mean()),r2_median=float(np.median(d2)),
                r0_le5=float((d0<=5).mean()),r2_le5=float((d2<=5).mean()),r0_le10=float((d0<=10).mean()),r2_le10=float((d2<=10).mean()),
                r2_worse_by_gt5cm=float((d2-d0>5).mean()),r2_better_by_gt5cm=float((d0-d2>5).mean())))
    write(FT/'visible_stats.json',out);print(json.dumps(out,indent=1))
if __name__=='__main__':
    st=sys.argv[1]
    if st=='prep':prep(*map(int,sys.argv[2:5]))
    elif st=='finalize':finalize()
    elif st=='test':
        gfie_ft.patch();_R0.update(load(FT/'r0.json'));R=gfie.rows();r=[one(R[i]) for i in [0,30000,65000,70000]];print(json.dumps(r,indent=1))
