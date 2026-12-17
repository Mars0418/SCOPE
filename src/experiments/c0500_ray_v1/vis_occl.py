"""2026-11-03: why do R2/R5 candidates still look occluded? For the 8 visualised frames + 200 random GFIE test frames (original GaT d0),
each selected R2 / R5 candidate is re-tested with stricter / different rules (labels unused):
 full   : occluder search over the WHOLE 6-px cloud (the filter only searches the radial-interval pool)
 rank1  : nearest point in the 1 deg cone as occluder (filter uses the 3rd nearest)
 m05    : margin 0.5%S instead of 2%S
 dense  : occluder search over a 2-px cloud (9x denser) instead of the 6-px cloud
 sparse : fewer than 3 points in the 1 deg cone (interval pool) -> no occlusion depth exists
 unseen : the eye->P segment (from 20 cm off the eye to P-2%S) runs >=6 cm through space the Kinect saw as BEHIND a surface
          (or outside the image), i.e. an occluder could exist that a single camera cannot capture.
Also counts cloud sizes (full depth pixels / 6-px / displayed 7000). Writes OUT/vis_batch2/occlusion_reasons.json."""
import json,sys
import numpy as np
from scipy.spatial import cKDTree
from experiments.c0500_ray_v1.common import *
from experiments.c0500_ray_v1 import gfie,candidates as cand
from experiments.c0500_ray_v1.vis_batch2 import r2_of,cloud_of
from experiments.gfie_c0400_v1 import common as gf
V=OUT/'vis_batch2'
def cloud_stride(D,st):
    vv,uu=np.mgrid[st//2:gf.H0:st,st//2:gf.W0:st];z=D[vv,uu];m=z>0
    return np.stack([(uu[m]+.5-gf.CX)/gf.FX*z[m],(vv[m]+.5-gf.CY)/gf.FY*z[m],z[m]],-1)
def occ(P,eye,C,rank,margin,S):
    v=C-eye;t=np.linalg.norm(v,axis=1);tree=cKDTree(v/t[:,None]);ch=2*np.sin(np.deg2rad(1.)/2)
    w=P-eye;tp=np.linalg.norm(w,axis=1);nb=tree.query_ball_point(w/tp[:,None],ch)
    out=np.zeros(len(P),bool);cnt=np.zeros(len(P),int)
    for i,n in enumerate(nb):
        d=np.sort(t[n]);cnt[i]=len(d)
        if len(d):out[i]=tp[i]>d[min(rank,len(d))-1]+margin*S
    return out,cnt
def unseen(P,eye,D,S):
    res=np.zeros(len(P),bool)
    for i,p in enumerate(P):
        L=np.linalg.norm(p-eye);g=(p-eye)/L;s=np.arange(20.,L-.02*S,2.)
        if len(s)==0:continue
        q=eye+s[:,None]*g;u=np.round(q[:,0]/q[:,2]*gf.FX+gf.CX-.5).astype(int);v=np.round(q[:,1]/q[:,2]*gf.FY+gf.CY-.5).astype(int)
        inside=(u>=0)&(u<gf.W0)&(v>=0)&(v<gf.H0)&(q[:,2]>0);d=np.zeros(len(s))
        d[inside]=D[v[inside],u[inside]];bad=~inside|((d>0)&(q[:,2]>d+3.))
        run=best=0
        for b in bad:run=run+1 if b else 0;best=max(best,run)
        res[i]=best>=3
    return res
def one(arg):
    row,r5=arg
    try:
        c=dict(np.load(gfie.CACHE/key(row['sample_id'])));D=gfie.depth_raster(row);cloud=cloud_of(row)
        eye=np.asarray(row['eye_cm'],float);S=float(np.linalg.norm(eye));ids=cand.in_interval(cloud,eye,c['distance_interval_m'])
        r2,_,_=r2_of(row,c,cloud);dense=cloud_stride(D,2);out=dict(sample_id=row['sample_id'],cloud_full_pixels=int((D>0).sum()),cloud_6px=len(cloud),
            cloud_2px=len(dense),interval_pool=len(ids),displayed=min(7000,len(cloud)))
        for nm,P in [('R2',np.asarray(r2,float)),('R5',np.asarray(r5,float))]:
            Ci=cloud[ids].astype(float)
            base,cnt=occ(P,eye,Ci,3,.02,S);full,_=occ(P,eye,cloud.astype(float),3,.02,S);r1,_=occ(P,eye,Ci,1,.02,S)
            m05,_=occ(P,eye,Ci,3,.005,S);dn,_=occ(P,eye,dense,3,.02,S);us=unseen(P,eye,D,S)
            out[nm]=dict(n=len(P),sanity_still_hidden=int(base.sum()),full=float(full.mean()),rank1=float(r1.mean()),m05=float(m05.mean()),dense=float(dn.mean()),
                sparse=float((cnt<3).mean()),unseen=float(us.mean()),any_rule=float((full|r1|m05|dn).mean()),any_incl_unseen=float((full|r1|m05|dn|us).mean()),
                unseen_only=float((us&~(full|r1|m05|dn)).mean()))
        return out
    except Exception as e:return dict(sample_id=row['sample_id'],error=repr(e)[:300])
def main(npr):
    from multiprocessing import Pool
    from experiments.c0500_ray_v1.data import Dataset
    ds=Dataset('GFIE','official',VARIANTS['R5'],'test',labels=False);ix={r['sample_id']:i for i,r in enumerate(ds.rows)}
    vis=[f['sample_id'] for f in load(V/'frames.json')['frames']]
    rng=np.random.default_rng(1);us=ds.usable_indices();rnd=[ds.rows[i]['sample_id'] for i in rng.choice(us,200,replace=False)]
    args=[]
    for sid in vis+rnd:
        x,_,_=ds.batch([ix[sid]],'cpu');m=x['query_mask'][0].numpy();args.append((ds.rows[ix[sid]],x['query_xyz_m'][0].numpy()[m]))
    with Pool(npr) as p:R=p.map(one,args,chunksize=2)
    ok=[r for r in R[8:] if 'error' not in r];summ={}
    for nm in ['R2','R5']:summ[nm]={k:float(np.mean([r[nm][k] for r in ok])) for k in ok[0][nm]}
    summ['cloud']={k:float(np.mean([r[k] for r in ok])) for k in ['cloud_full_pixels','cloud_6px','cloud_2px','interval_pool','displayed']}
    write(V/'occlusion_reasons.json',dict(rules=__doc__,vis_frames=R[:8],random200_mean=summ,random_errors=sum('error' in r for r in R[8:]),utc=now()))
    print(json.dumps(dict(vis=R[:8],mean=summ),indent=1))
if __name__=='__main__':main(int(sys.argv[1]))
