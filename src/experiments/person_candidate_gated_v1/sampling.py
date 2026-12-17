"""R5 ray-to-visible-surface candidate sampler adapter."""
import hashlib
import math
from pathlib import Path
import numpy as np

def fit_ray_sigma(initial_world, target_world, eye_world, *, split):
    """Fit only on labelled TRAIN predictions; caller records checkpoint/split hashes."""
    if split != "train":
        raise ValueError("Ray width may only be fitted on training data")
    d = np.asarray(initial_world, dtype=float)
    g = np.asarray(target_world, dtype=float)-np.asarray(eye_world, dtype=float)
    if d.ndim != 2 or d.shape[1] != 3 or d.shape != g.shape or not len(d):
        raise ValueError("Expected matching nonempty Nx3 vectors")
    nd, ng = np.linalg.norm(d, axis=1), np.linalg.norm(g, axis=1)
    if not np.isfinite(d).all() or not np.isfinite(g).all() or (nd <= 0).any() or (ng <= 0).any():
        raise ValueError("Invalid training direction; audit rather than silently drop")
    theta = np.rad2deg(np.arccos(np.clip(((d/nd[:, None])*(g/ng[:, None])).sum(1), -1, 1)))
    sigma = float(np.median(theta)/.6745)
    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("Degenerate fitted ray width")
    return dict(sigma_deg=sigma, median_angle_deg=float(np.median(theta)), n=len(d), split="train")

def select_r5(cloud_cm, eye_cm, initial_world, interval_cm, scale_cm, sample_id,
              *, sigma_deg, direction_source_sha256, budget=400, prepared_pool=None):
    """R5 unchanged legacy algorithm: ray sampling, eye-visible surface matching,
    15 cm head exclusion, and at most 400 de-duplicated candidates. Outputs stay
    in dataset axes; historical cache names ending in _m do not change units.
    """
    from experiments.c0500_ray_v1 import candidates as legacy
    cloud = np.asarray(cloud_cm, np.float32)
    eye, direction = np.asarray(eye_cm, float), np.asarray(initial_world, float)
    interval = np.asarray(interval_cm, float)
    if cloud.ndim != 2 or cloud.shape[1] != 3 or not np.isfinite(cloud).all():
        raise ValueError("Expected finite Nx3 centimetre cloud")
    if eye.shape != (3,) or direction.shape != (3,) or not np.isfinite(eye).all() or not np.isfinite(direction).all() or np.linalg.norm(direction) <= 0:
        raise ValueError("Invalid eye/direction")
    if interval.shape != (2,) or not np.isfinite(interval).all() or not 0 <= interval[0] < interval[1]:
        raise ValueError("Invalid radial interval")
    if not math.isfinite(scale_cm) or scale_cm <= 0 or not math.isfinite(sigma_deg) or sigma_deg <= 0 or not 1 <= budget <= 400:
        raise ValueError("Invalid scale/sigma/budget")
    if len(direction_source_sha256) != 64 or any(c not in "0123456789abcdef" for c in direction_source_sha256):
        raise ValueError("Supply the frozen direction checkpoint SHA-256")
    direction = direction/np.linalg.norm(direction)
    points, ids, info = ray_select_bounded(cloud, eye, direction, interval, scale_cm,
                                         sample_id, sigma_deg, budget=budget, prepared_pool=prepared_pool)
    source = Path(__file__)
    info["legacy_reference_sha256"]=hashlib.sha256(Path(legacy.__file__).read_bytes()).hexdigest()
    info.update(sampler="R5", source=str(source), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                coordinate_unit="cm", coordinate_axes="dataset", direction_source_sha256=direction_source_sha256,
                proposal_direction_world=direction.tolist(), budget=budget)
    if len(points) == 0:
        info.update(status="abstain", reason="no_ray_surface_hit")
    else:
        info["status"] = "ready"
    return dict(query_xyz_cm=points, query_mask=np.ones(len(points), bool),
                source_indices=ids, proposal_direction_world=direction.astype(np.float32), provenance=info)


def ray_select_bounded(cloud,eye,direction,interval,scale,sid,sigma_deg,budget=400,prepared_pool=None):
    """Exact R5 rule with bounded neighbourhood batches for full measured-depth clouds.
    No point-cloud subsampling. Same random rays, angular neighbourhoods and kth
    nearest depth rule as legacy.ray_select; tested for identical selections.
    """
    from scipy.spatial import cKDTree
    from experiments.c0500_ray_v1 import candidates as old
    from experiments.c0500_ray_v1.common import VISIBILITY
    cfg=old.RAY;cloud=np.asarray(cloud,np.float32);eye=np.asarray(eye,float)
    vis,base = prepared_pool if prepared_pool is not None else r5_visible_pool(cloud,eye,interval,scale)
    meta=dict(base,sigma_deg=float(sigma_deg),rays=0,hits=0)
    if not len(vis):return np.zeros((0,3),np.float32),vis,meta
    v=cloud[vis].astype(float)-eye;tree=cKDTree(v/np.linalg.norm(v,axis=1,keepdims=True))
    d,r,up=old._basis(np.asarray(direction,float))
    rng=np.random.default_rng(int.from_bytes(hashlib.sha256(f'ray42:{sid}'.encode()).digest()[:8],'little'))
    tol=2*np.sin(np.deg2rad(cfg['ray_tolerance_deg'])/2);mx=np.deg2rad(cfg['max_deg']);s=np.deg2rad(sigma_deg)
    chosen=[];seen=set()
    for _ in range(cfg['max_rounds']):
        m=cfg['rays_per_round'];uni=rng.random(m)<cfg['uniform_fraction'];th=np.abs(rng.normal(0,s,m))
        while (th>mx).any():k=th>mx;th[k]=np.abs(rng.normal(0,s,k.sum()))
        th[uni]=np.arccos(rng.uniform(np.cos(mx),1,uni.sum()));ph=rng.uniform(0,2*np.pi,m)
        rays=np.cos(th)[:,None]*d+np.sin(th)[:,None]*(np.cos(ph)[:,None]*r+np.sin(ph)[:,None]*up)
        dist,j=tree.query(rays,k=1,workers=1);meta['rays']+=m
        for dd,jj in zip(dist,j):
            if dd<=tol:
                meta['hits']+=1
                if jj not in seen:seen.add(jj);chosen.append(jj)
            if len(chosen)>=budget:break
        if len(chosen)>=budget:break
    sel=vis[np.array(chosen,int)];pts=cloud[sel].copy()
    th=np.degrees(np.arccos(np.clip((pts-eye)@d/np.linalg.norm(pts-eye,axis=1),-1,1)))
    bins=[0,5,10,15,30,60,90,180.00001]
    meta.update(selected=len(sel),selected_histogram=np.histogram(th,bins)[0].tolist(),angle_bins_degrees=bins)
    return pts,sel,meta


def r5_visible_pool(cloud,eye,interval,scale):
    from scipy.spatial import cKDTree
    from experiments.c0500_ray_v1 import candidates as old
    from experiments.c0500_ray_v1.common import VISIBILITY
    cfg=old.RAY;cloud=np.asarray(cloud,np.float32);eye=np.asarray(eye,float)
    ids=old.in_interval(cloud,eye,interval);n0=len(ids)
    ids=ids[np.linalg.norm(cloud[ids].astype(float)-eye,axis=1)>cfg['head_radius_cm']]
    n_head=n0-len(ids)
    v=cloud[ids].astype(float)-eye;t=np.linalg.norm(v,axis=1);u=v/t[:,None]
    tree=cKDTree(u);keep=np.zeros(len(ids),bool)
    chord=2*np.sin(np.deg2rad(VISIBILITY['cone_deg'])/2)
    for start in range(0,len(ids),128):
        neighbours=tree.query_ball_point(u[start:start+128],chord,workers=1)
        for offset,nb in enumerate(neighbours):
            depths=t[nb];k=min(VISIBILITY['occluder_rank'],len(depths))-1
            keep[start+offset]=t[start+offset]<=np.partition(depths,k)[k]+VISIBILITY['margin_scale_fraction']*scale
    vis=ids[keep]
    return vis,dict(pool=n0,head_removed=int(n_head),visible=len(vis))
