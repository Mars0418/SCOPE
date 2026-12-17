"""Continuous angular-density WSE over real surface points; no label access."""
import ctypes
import hashlib
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

LIB=Path(__file__).with_name('angular_wse.so')
CONFIG=dict(budget=1200,seed=42,sigma_degrees=15.,floor=.02,
    density='0.02+0.98*exp(-theta**2/(2*15deg**2))',angular_cutoff=None,
    radius='base/sqrt(density); symmetric pair radius = arithmetic mean',
    base_radius='2*GetMaxPoissonDiskRadius(2,budget,sum(knn_area_i*density_i))',
    area='knn16 per-point pi*r16^2/16; approximate surface area',
    radial='unchanged head-box-eye near/P95 from factorial inputs',
    shortfall='all distinct real surface points, no artificial fill',
    implementation='cyCodeBase elimination with custom variable-radius weight; not unmodified uniform WSE')


def density(theta):
    return CONFIG['floor']+(1-CONFIG['floor'])*np.exp(-.5*(np.asarray(theta)/np.deg2rad(CONFIG['sigma_degrees']))**2)


@lru_cache(maxsize=1)
def library():
    lib=ctypes.CDLL(str(LIB));ptr=ctypes.POINTER(ctypes.c_double)
    lib.angular_wse.argtypes=[ptr,ptr,ctypes.c_int,ctypes.c_int,ctypes.c_double,
        ctypes.POINTER(ctypes.c_int),ptr]
    lib.angular_wse.restype=ctypes.c_int
    return lib


def select(cloud,eye,direction,interval,scale,sid,budget=1200):
    cloud=np.asarray(cloud,np.float32);eye=np.asarray(eye,float);direction=np.asarray(direction,float)
    if not np.isfinite(scale) or scale<=0 or budget<1:raise ValueError('invalid scale/budget')
    direction=direction/np.linalg.norm(direction)
    delta=cloud.astype(float)-eye;radius=np.linalg.norm(delta,axis=-1)
    ids=np.flatnonzero(np.isfinite(cloud).all(-1)&(radius>=interval[0])&(radius<=interval[1])&(radius>0))
    if len(ids):
        _,unique=np.unique(cloud[ids],axis=0,return_index=True);ids=ids[np.sort(unique)]
    token=int.from_bytes(hashlib.sha256(f'42:{sid}'.encode()).digest()[:8],'little')
    ids=ids[np.random.default_rng(token).permutation(len(ids))]
    norm=np.ascontiguousarray((cloud[ids].astype(float)-eye)/scale)
    theta=np.arccos(np.clip(norm@direction/np.maximum(np.linalg.norm(norm,axis=-1),1e-12),-1,1))
    rho=np.ascontiguousarray(density(theta));weighted_area=maxradius=None
    if len(ids)>budget:
        k=min(16,len(ids)-1)
        distance=cKDTree(norm).query(norm,k=[k+1],workers=1)[0][:,0]
        weighted_area=float((np.pi*distance**2/k*rho).sum())
        if not np.isfinite(weighted_area) or weighted_area<=1e-15:raise ValueError('degenerate weighted area')
        chosen=np.empty(budget,np.int32);r=ctypes.c_double();ptr=ctypes.POINTER(ctypes.c_double)
        err=library().angular_wse(norm.ctypes.data_as(ptr),rho.ctypes.data_as(ptr),len(ids),budget,
            weighted_area,chosen.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),ctypes.byref(r))
        if err:raise RuntimeError(f'angular WSE returned {err}')
        assert len(np.unique(chosen))==budget and chosen.min()>=0 and chosen.max()<len(ids)
        maxradius=float(r.value)
    else:chosen=np.arange(len(ids))
    original=ids[chosen];points=cloud[original].copy()
    assert len(np.unique(points,axis=0))==len(points)
    bins=[0,5,10,15,30,60,90,180.00001]
    meta=dict(pool=len(ids),selected=len(points),weighted_area=weighted_area,max_weight_radius=maxradius,
        angle_bins_degrees=bins,pool_histogram=np.histogram(np.rad2deg(theta),bins)[0].tolist(),
        selected_histogram=np.histogram(np.rad2deg(theta[chosen]),bins)[0].tolist(),
        exact_native_subset=True,shortfall=max(0,budget-len(points)))
    return points,original,meta
