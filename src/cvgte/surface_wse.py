"""Label-free native-surface subset selection using official Yuksel 2015 WSE."""
import ctypes,hashlib
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from .w3_sampling import inside
ROOT=Path("/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project")
LIB=ROOT/"envs/wse_runtime/libwse_surface.so"
CONFIG=dict(budget=1200,seed=42,algorithm="Cem Yuksel 2015 Weighted Sample Elimination; official cyCodeBase",
    domain_dimensions=2,coordinate_dimensions=3,alpha=8,beta=.65,gamma=1.5,weight_limiting=True,
    area_estimator="sum(pi * r_k**2 / k), k=16 nearest-other points, on normalized input surface pool",
    input="existing filtered Pi3X proposal_cloud; <=50000 native retained points; no new inference",
    radius_rule="2 * GetMaxPoissonDiskRadius(2, N, estimated_surface_area)",
    variants=["fixed12","adaptive_W2"],point_shortfall="return all unique real points; no duplication, no air fill",
    distances="Euclidean neighborhood, not geodesic; approximate area-uniform, not exact",
    GT_input=False,training=False)
@lru_cache(maxsize=1)
def library():
    lib=ctypes.CDLL(str(LIB))
    ptr=ctypes.POINTER(ctypes.c_double)
    lib.wse_surface.argtypes=[ptr,ctypes.c_int,ctypes.c_int,ctypes.c_double,ptr,ptr]
    lib.wse_surface.restype=ctypes.c_int
    return lib
def area_knn(points,k=16):
    """Engineering area estimate, not supplied by paper or a mesh area oracle."""
    pts=np.asarray(points,float);n=len(pts)
    if n<3:return 0.
    k=min(k,n-1)
    distances,_=cKDTree(pts).query(pts,k=[k+1],workers=1)
    return float(np.pi*np.square(distances[:,0]).sum()/k)
def spacing(points):
    p=np.asarray(points,float)
    if len(p)<2:return dict(n=len(p),min=None,p05=None,median=None,cv=None)
    d=cKDTree(p).query(p,k=2,workers=1)[0][:,1]
    return dict(n=len(p),min=float(d.min()),p05=float(np.percentile(d,5)),
        median=float(np.median(d)),cv=float(d.std()/max(d.mean(),1e-15)))
def select_surface(cloud,eye,direction,theta,interval,scale,sid,budget=1200,seed=42):
    """Return original world-coordinate cloud points and their original indices.
    Empty/short pools stay empty/short. No GT, images, predicted probabilities, or loss.
    """
    cloud=np.asarray(cloud,np.float32);eye=np.asarray(eye,float)
    if cloud.ndim!=2 or cloud.shape[1]!=3 or budget<1 or not np.isfinite(scale) or scale<=0:
        raise ValueError("invalid point cloud / scale / budget")
    ids=np.flatnonzero(inside(cloud,eye,direction,theta,interval))
    raw_n=len(ids)
    if raw_n:
        _,unique=np.unique(cloud[ids],axis=0,return_index=True);ids=ids[np.sort(unique)]
    pool=cloud[ids]
    token=int.from_bytes(hashlib.sha256(f"{seed}:{sid}".encode()).digest()[:8],"little")
    order=np.random.default_rng(token).permutation(len(ids));ids=ids[order];pool=cloud[ids]
    m=min(len(pool),budget)
    area=radius=None
    if len(pool)>budget:
        norm=np.ascontiguousarray((pool.astype(float)-eye)/scale)
        area=area_knn(norm)
        if not np.isfinite(area) or area<=1e-15:raise ValueError("degenerate surface area")
        out=np.empty((budget,3),np.float64);radius=ctypes.c_double()
        ptr=ctypes.POINTER(ctypes.c_double)
        err=library().wse_surface(norm.ctypes.data_as(ptr),len(norm),budget,area,
            out.ctypes.data_as(ptr),ctypes.byref(radius))
        if err:raise RuntimeError(f"official WSE returned {err}")
        distance,local=cKDTree(norm).query(out,k=1,workers=1)
        if distance.max()>1e-12 or len(np.unique(local))!=budget:
            raise RuntimeError("WSE must return distinct unchanged input points")
        selected_ids=ids[local];radius=float(radius.value)
    else:selected_ids=ids
    points=cloud[selected_ids].copy()
    if not np.array_equal(points,cloud[selected_ids]):raise AssertionError("not source subset")
    if len(points) and not inside(points,eye,direction,theta,interval).all():raise AssertionError("outside cone")
    meta=dict(raw_cone_points=raw_n,unique_cone_points=len(pool),selected=len(points),requested=budget,
        shortfall=budget-len(points),status="empty_surface" if not len(points) else ("short_surface" if len(points)<budget else "complete"),
        area_normalized=area,weight_support_distance_normalized=radius,area_estimator_k=16,
        exact_original_subset=True,unique_selected=len(np.unique(points,axis=0)),
        original_indices_sha256=hashlib.sha256(selected_ids.astype("<i8").tobytes()).hexdigest(),
        selected_spacing=spacing((points-eye)/scale),random_spacing=spacing((pool[:m]-eye)/scale))
    return points,selected_ids,meta

