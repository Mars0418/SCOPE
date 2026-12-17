"""Resolve missing finite scene limit using DA3 surfaces, without gaze labels."""
import numpy as np
from .common import OUT,rows,cache_path,atomic

def main():
    intervals={};records=[]
    for row in rows():
        path=cache_path(row)
        with np.load(path) as a:
            depth=a['depth_m'].astype(np.float64);Ks=a['K'];RTs=a['RT'];eye=a['eye_xyz_m']
            lo,oldhi=a['distance_interval_m'];distances=[]
            yy,xx=np.mgrid[0:448:8,0:448:8];pixel=np.stack([xx,yy,np.ones_like(xx)],-1)
            for i,(K,RT) in enumerate(zip(Ks,RTs)):
                d=depth[i,::8,::8];valid=np.isfinite(d)&(d>0)
                camera=(pixel@np.linalg.inv(K).T)*d[...,None]
                world=(camera-RT[:,3])@RT[:,:3]
                distances.extend(np.linalg.norm(world[valid]-eye,axis=-1).tolist())
            cap=float(np.percentile(distances,99));hi=min(float(oldhi),cap)
            assert np.isfinite(hi) and hi>lo,(row['sample_id'],lo,hi)
            intervals[str(path)]=[float(lo),hi]
            records.append(dict(sample_id=row['sample_id'],old_hi_m=float(oldhi),cap_m=cap,hi_m=hi))
    summary=dict(samples=len(records),changed=sum(r['hi_m']<r['old_hi_m'] for r in records),
                 max_old_hi_m=max(r['old_hi_m'] for r in records),
                 new_hi_percentiles_m=np.percentile([r['hi_m'] for r in records],[0,50,90,95,99,100]).tolist())
    atomic(OUT/'finite_bounds.json',dict(intervals=intervals,records=records,summary=summary,
          method='P99 eye-centered Euclidean range of aligned six-view DA3 surfaces, stride8; cap all frustum intervals; no gaze labels'))
    from .protocol import freeze
    freeze()
    print('FINITE_BOUNDS',summary,flush=True)

if __name__=='__main__':main()
