"""Candidate pools. No labels are read here.
visible: eye-centred z-buffer. For each surface point p (distance t_p from the eye), look at all surface points whose
direction from the eye is within cone_deg of p's direction. The occluder depth is the occluder_rank-th smallest distance
among them (rank>1 so that one or two floating points do not hide a real surface). p is kept if
t_p <= occluder depth + margin_scale_fraction*scale. Everything behind the first visible surface is dropped."""
import ctypes
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from experiments.gaze_interaction_v1 import sampling
from experiments.c0500_ray_v1.common import BUDGET,VISIBILITY


_lib=ctypes.CDLL(str(Path(__file__).with_name('pair_count.so')))
_count_pairs=_lib.count_pairs
_count_pairs.argtypes=[np.ctypeslib.ndpointer(dtype=np.int64,flags='C_CONTIGUOUS'),ctypes.c_int64,np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS'),ctypes.c_double,ctypes.c_int64,np.ctypeslib.ndpointer(dtype=np.int64,flags='C_CONTIGUOUS')]
_count_pairs.restype=None

def in_interval(cloud,eye,interval):
    cloud=np.asarray(cloud,np.float32);r=np.linalg.norm(cloud.astype(float)-eye,axis=-1)
    return np.flatnonzero(np.isfinite(cloud).all(-1)&(r>=interval[0])&(r<=interval[1])&(r>0))

def visible_ids(cloud,eye,scale,ids,cone_deg=VISIBILITY['cone_deg'],margin=VISIBILITY['margin_scale_fraction'],rank=VISIBILITY['occluder_rank'],_precomputed=None):
    """Exact rank criterion via unordered angular-neighbor pairs, no Python per-point sort.
    Original rejects i iff distance_i > kth_distance + margin*scale.
    Equivalently >=rank neighbors j satisfy distance_i > distance_j + margin*scale.
    Self cannot occlude itself for nonnegative margin. Preserve addition order.
    """
    if len(ids)==0:return ids,dict(pool=0,visible=0)
    if margin*scale < 0 or rank < 1:raise ValueError('nonnegative margin and positive rank required')
    if _precomputed is None:
        v=cloud[ids].astype(float)-eye;t=np.linalg.norm(v,axis=-1);u=v/t[:,None]
    else:t,u=_precomputed
    chord=2*np.sin(np.deg2rad(cone_deg)/2)
    pairs=cKDTree(u).query_pairs(chord,eps=0,output_type='ndarray')
    count=np.zeros(len(ids),np.int64)
    _count_pairs(pairs,len(pairs),t,margin*scale,rank,count)
    keep=count<rank
    return ids[keep],dict(pool=int(len(ids)),visible=int(keep.sum()))


def pools(cloud,eye,interval,scale):
    """Indices into cloud for both pools; eye-dependent only (fold-independent)."""
    cloud=np.asarray(cloud,np.float32);eye=np.asarray(eye,float)
    ids=in_interval(cloud,eye,interval);vis,info=visible_ids(cloud,eye,scale,ids)
    return dict(all=ids,visible=vis),info

def select(cloud,ids,eye,direction,interval,scale,sid):
    """Same angular-density WSE (sigma 15 deg, floor .02, budget 400) as C0400, applied to the given pool."""
    cloud=np.asarray(cloud,np.float32)
    points,local,meta=sampling.select(cloud[ids],np.asarray(eye,float),direction,interval,scale,sid,BUDGET)
    return points,ids[local],meta

# ---- Ray candidates (batch 2) ----
# Candidates are sampled by RAY ANGLE, not by surface area: rays leave the eye with angle theta from the initial direction,
# theta ~ |N(0, sigma)| (prob 1-uniform_fraction) or uniform on the spherical cap up to max_deg (prob uniform_fraction);
# nothing beyond max_deg (blind spot, Horanyi et al. 2023 FOV). Each ray takes the first visible surface point along it
# (front-most, as in the visual-ray selection discussed there); points within head_radius of the eye are removed first
# (Horanyi's head-box zeroing, done in 3D so the background behind the head is kept). sigma is fitted on the TRAIN split only.
RAY=dict(uniform_fraction=.1,max_deg=90.,head_radius_cm=15.,ray_tolerance_deg=1.,rays_per_round=2000,max_rounds=20)
import hashlib
def _basis(d):
    d=d/np.linalg.norm(d);ref=np.array([0.,1.,0.]) if abs(d[1])<.99 else np.array([1.,0.,0.])
    r=np.cross(d,ref);r/=np.linalg.norm(r);return d,r,np.cross(r,d)
# 2026-11-05 (Mars): optional 'rayleigh' ray law. The half-normal law on theta (uniform phi) has a solid-angle density
# ~ exp(-theta^2/2s^2)/sin(theta), which diverges at the initial direction (measured 17-20x the uniform density at 0-5 deg).
# 'rayleigh' = isotropic 2D Gaussian in the tangent plane: theta ~ Rayleigh(s), solid-angle density ~ exp(-theta^2/2s^2), flat top.
# Its s is fitted as median(train angle error)/sqrt(2 ln 2) (= /1.1774). Default stays 'halfnormal' (R4-R7 unchanged).
def rayleigh_sigma(median_deg):return float(median_deg)/float(np.sqrt(2*np.log(2)))
def ray_select(cloud,eye,direction,interval,scale,sid,sigma_deg,budget=BUDGET,cfg=RAY,law='halfnormal'):
    cloud=np.asarray(cloud,np.float32);eye=np.asarray(eye,float)
    vectors=cloud.astype(float)-eye;radius=np.linalg.norm(vectors,axis=-1)
    ids=np.flatnonzero(np.isfinite(cloud).all(-1)&(radius>=interval[0])&(radius<=interval[1])&(radius>0));n0=len(ids)
    ids=ids[radius[ids]>cfg['head_radius_cm']];n_head=n0-len(ids)
    unit=vectors[ids]/radius[ids,None]
    vis,info=visible_ids(cloud,eye,scale,ids,_precomputed=(radius[ids],unit))
    meta=dict(pool=n0,head_removed=int(n_head),visible=int(len(vis)),sigma_deg=float(sigma_deg),law=law,rays=0,hits=0)
    if len(vis)==0:return np.zeros((0,3),np.float32),vis,meta
    u=unit[np.searchsorted(ids,vis)];tree=cKDTree(u)
    d,r,up=_basis(np.asarray(direction,float))
    rng=np.random.default_rng(int.from_bytes(hashlib.sha256(f'ray42:{sid}'.encode()).digest()[:8],'little'))
    tol=2*np.sin(np.deg2rad(cfg['ray_tolerance_deg'])/2);mx=np.deg2rad(cfg['max_deg']);s=np.deg2rad(sigma_deg)
    chosen=[];seen=set()
    for _ in range(cfg['max_rounds']):
        m=cfg['rays_per_round'];uni=rng.random(m)<cfg['uniform_fraction']
        draw=(lambda k:np.abs(rng.normal(0,s,k))) if law=='halfnormal' else (lambda k:s*np.sqrt(-2*np.log1p(-rng.random(k))))
        th=draw(m)
        while (th>mx).any():k=th>mx;th[k]=draw(k.sum())
        th[uni]=np.arccos(rng.uniform(np.cos(mx),1,uni.sum()))
        ph=rng.uniform(0,2*np.pi,m)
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
    bins=[0,5,10,15,30,60,90,180.00001];meta.update(selected=int(len(sel)),selected_histogram=np.histogram(th,bins)[0].tolist(),angle_bins_degrees=bins)
    return pts,sel,meta
