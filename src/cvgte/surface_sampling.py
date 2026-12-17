
"""Label-free surface-distance proposals and equal-budget ray sampling."""
import numpy as np
from .sampling import paired_seed
def surface_proposals(eye,rays,points,scene_scale,interval,maximum=8,angle_degrees=2.):
    lo,hi=np.asarray(interval);rays=np.asarray(rays,float);p=np.asarray(points,float)
    p=p[np.isfinite(p).all(-1)]
    rho0=scene_scale*.005;gap=scene_scale*.02
    centers=np.zeros((len(rays),maximum),np.float32)
    widths=np.zeros_like(centers);counts=np.zeros(len(rays),np.int32)
    vectors=p-np.asarray(eye);tan=np.tan(np.deg2rad(angle_degrees))
    for i,r in enumerate(rays):
        t=vectors@r
        distance=np.linalg.norm(vectors-t[:,None]*r,axis=-1)
        m=(t>=lo)&(t<=hi)&(distance<=rho0+tan*t)
        selected=np.sort(t[m])
        if not len(selected):continue
        groups=np.split(selected,np.flatnonzero(np.diff(selected)>gap)+1)
        # Equal-depth coverage, not largest-density group selection.
        if len(groups)>maximum:
            groups=[groups[k] for k in np.linspace(0,len(groups)-1,maximum,dtype=int)]
        for j,g in enumerate(groups):
            centers[i,j]=np.median(g)
            widths[i,j]=max(scene_scale*.01,float(np.percentile(g,90)-np.percentile(g,10))/2)
        counts[i]=len(groups)
    return centers,widths,counts
def queries(a,sid,strategy,epoch=0,seed=42,jitter=False):
    eye=np.asarray(a['eye_xyz_m'],float);rays=np.asarray(a['rays_world'],float)
    lo,hi=map(float,a['distance_interval_m']);n=int(a['points_per_ray'])
    if n!=48:raise ValueError('locked 48 points per ray')
    rng=np.random.default_rng(paired_seed(sid,epoch,seed))
    distance=np.broadcast_to(np.linspace(lo,hi,n),(len(rays),n)).copy()
    if jitter:distance+=rng.uniform(-.5,.5,distance.shape)*(hi-lo)/(n-1)
    fallback=0
    if strategy=='surface_mixed':
        for i in range(len(rays)):
            c=int(a['surface_counts'][i])
            if not c:fallback+=1;continue
            d=np.linspace(lo,hi,14)
            if jitter:d+=rng.uniform(-.5,.5,14)*(hi-lo)/13
            pieces=[]
            # 34 surface points allocated equally across distance clusters.
            base,extra=divmod(34,c)
            for j in range(c):
                count=base+(j<extra);center=float(a['surface_centers'][i,j]);width=float(a['surface_widths'][i,j])
                offsets=rng.uniform(-1,1,count) if jitter else (np.arange(count)+.5)*2/count-1
                pieces.extend((center+width*offsets).tolist())
            distance[i]=np.r_[d,pieces]
    elif strategy!='uniform':raise ValueError('GT-only strategy must be uniform or surface_mixed')
    distance=np.clip(distance,lo,hi)
    # Sorting avoids accidental ray-order semantics differences.
    distance.sort(axis=-1)
    return (eye[None,None]+rays[:,None]*distance[...,None]).reshape(-1,3).astype(np.float32),fallback
def rasterize_depth(points,valid,K,poses,height,width):
    """Official camera-Z z-buffer; no depth hallucination or gaze input."""
    cloud=np.asarray(points)[np.asarray(valid)&np.isfinite(points).all(-1)]
    depths=[]
    for i in range(len(poses)):
        rt=np.linalg.inv(poses[i]);camera=cloud@rt[:3,:3].T+rt[:3,3]
        z=camera[:,2];pixel=camera@K[i].T
        with np.errstate(divide='ignore',invalid='ignore'):uv=pixel[:,:2]/pixel[:,2:]
        m=(z>0)&np.isfinite(uv).all(1)&(uv[:,0]>=0)&(uv[:,0]<width)&(uv[:,1]>=0)&(uv[:,1]<height)
        xy=np.floor(uv[m]+.5).astype(int);xy[:,0]=np.clip(xy[:,0],0,width-1);xy[:,1]=np.clip(xy[:,1],0,height-1)
        depth=np.full(height*width,np.inf,np.float32)
        np.minimum.at(depth,xy[:,1]*width+xy[:,0],z[m])
        depths.append(np.where(np.isfinite(depth),depth,0).reshape(height,width))
    depth=np.stack(depths)
    return depth,depth>0
