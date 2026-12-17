"""Geometric segmentation of the FULL scene point cloud (no learning, no labels), for the visualised cases:
voxel downsample (2 cm) -> iterative RANSAC planes (each plane split into connected pieces) -> DBSCAN on the remaining points.
Candidates inherit the segment of their nearest cloud point (<= 6 cm, else -1). Writes outputs/c0500_ray_v1/vis_c6/seg_geo.json.
Oracle metric: if the model picked the segment containing the target's nearest candidate, centroid error = |centroid - target|."""
import json
import numpy as np
from scipy.spatial import cKDTree
from sklearn.cluster import DBSCAN
from .common import *
from .data import rows as drows
CFG=dict(voxel_cm=2.,plane_thresh_cm=2.,plane_min_frac=.08,max_planes=6,ransac_iters=400,plane_split_eps_cm=8.,dbscan_eps_cm=5.,dbscan_min=8,assign_cm=6.,
         sample_cloud=8000)
def voxel(p,s):
    k=np.floor(p/s).astype(np.int64);_,i=np.unique(k,axis=0,return_index=True);return p[np.sort(i)]
def ransac_plane(p,th,iters,rng):
    best=None;bn=0
    for _ in range(iters):
        a,b,c=p[rng.choice(len(p),3,replace=False)];n=np.cross(b-a,c-a);l=np.linalg.norm(n)
        if l<1e-9:continue
        n/=l;inl=np.abs((p-a)@n)<th;k=inl.sum()
        if k>bn:bn,best=k,inl
    return best
def segment(cloud,cfg=CFG,seed=0):
    rng=np.random.default_rng(seed);p=voxel(cloud.astype(float),cfg['voxel_cm']);lab=-np.ones(len(p),int);nxt=0;rest=np.arange(len(p))
    for _ in range(cfg['max_planes']):
        if len(rest)<100:break
        inl=ransac_plane(p[rest],cfg['plane_thresh_cm'],cfg['ransac_iters'],rng)
        if inl is None or inl.sum()<cfg['plane_min_frac']*len(p):break
        ids=rest[inl];sub=DBSCAN(eps=cfg['plane_split_eps_cm'],min_samples=cfg['dbscan_min']).fit_predict(p[ids])
        for s in np.unique(sub[sub>=0]):lab[ids[sub==s]]=nxt;nxt+=1
        rest=rest[~inl]
    if len(rest):
        sub=DBSCAN(eps=cfg['dbscan_eps_cm'],min_samples=cfg['dbscan_min']).fit_predict(p[rest])
        for s in np.unique(sub[sub>=0]):lab[rest[sub==s]]=nxt;nxt+=1
    return p,lab,nxt
def cloud_of(ds,row):
    if ds=='MVGT':
        with np.load(row['cache_path']) as z:return z['proposal_cloud'].astype(float)
    from experiments.gfie_c0400_v1 import common as gf
    D=np.load(row['depth']).astype(np.float32)*gf.CM;D[~np.isfinite(D)|(D<=0)]=0
    vv,uu=np.mgrid[1:gf.H0:3,1:gf.W0:3];z=D[vv,uu];m=z>0
    return np.stack([(uu[m]+.5-gf.CX)/gf.FX*z[m],(vv[m]+.5-gf.CY)/gf.FY*z[m],z[m]],-1)
def main():
    cases=load(OUT/'vis_c6'/'cases.json')['cases'];out=[]
    for c in cases:
        ds=c['dataset'];row={r['sample_id']:r for r in drows(ds,c['fold'])}[c['sample_id']]
        p,lab,n=segment(cloud_of(ds,row));tree=cKDTree(p);pts=np.asarray(c['points']);T=np.asarray(c['target'])
        d,j=tree.query(pts);cl=np.where(d<=CFG['assign_cm'],lab[j],-1)
        ti=int(np.argmin(np.linalg.norm(pts-T,axis=1)));g=cl[ti]
        def stats(labels):
            used=[k for k in np.unique(labels) if k>=0];cnt=np.array([np.sum(labels==k) for k in used])
            pp=cnt/cnt.sum() if len(cnt) else np.array([1.]);eff=float(np.exp(-(pp*np.log(pp)).sum()))
            k=labels[ti]
            if k<0:return dict(regions=len(used),effective=eff,gt_region_points=0,oracle_centroid_cm=None,gt_region_radius_cm=None)
            m=pts[labels==k];cen=m.mean(0)
            return dict(regions=len(used),effective=eff,gt_region_points=int(len(m)),oracle_centroid_cm=float(np.linalg.norm(cen-T)),
                gt_region_radius_cm=float(np.linalg.norm(m-cen,axis=1).mean()),unassigned=int((labels<0).sum()))
        sel=np.random.default_rng(0).choice(len(p),min(CFG['sample_cloud'],len(p)),replace=False)
        out.append(dict(sample_id=c['sample_id'],dataset=ds,cloud=np.round(p[sel]).astype(int).tolist(),cloud_label=lab[sel].tolist(),
            cand_label=cl.tolist(),segments=int(n),geo=stats(cl),kmeans=stats(np.asarray(c['region']))))
        print(c['sample_id'],'segments',n,'geo',out[-1]['geo'],'kmeans',out[-1]['kmeans'],flush=True)
    write(OUT/'vis_c6'/'seg_geo.json',dict(config=CFG,cases=out,utc=now()))
if __name__=='__main__':main()
