"""Exact-result optimization candidates. Promote only after pixel/tensor/prediction checks."""
from pathlib import Path
import ctypes
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np

_lib=ctypes.CDLL(str(Path(__file__).with_name('zmin.so')))
_lib.zmin.argtypes=[np.ctypeslib.ndpointer(np.int64,flags='C_CONTIGUOUS'),np.ctypeslib.ndpointer(np.float32,flags='C_CONTIGUOUS'),ctypes.c_int64,np.ctypeslib.ndpointer(np.float32,flags='C_CONTIGUOUS'),ctypes.c_int64]
_lib.zmin.restype=None

def zmin(indices,z,size):
    indices=np.ascontiguousarray(indices,dtype=np.int64);z=np.ascontiguousarray(z,dtype=np.float32)
    if len(indices)!=len(z):raise ValueError('index/depth length mismatch')
    if not np.isfinite(z).all():raise ValueError('call with finite positive depths only')
    out=np.empty(size,np.float32);_lib.zmin(indices,z,len(z),out,size);return out

class UndistortMaps:
    """Reuse calibration-only maps; image pixels are always read/decode/remapped afresh.
    Bounded by bytes so full 4000x3000 maps cannot silently consume many GiB.
    """
    def __init__(self,max_bytes=768*2**20):self.cache=OrderedDict();self.bytes=0;self.max_bytes=max_bytes;self.builds=0
    def apply(self,image,K,dist,newK=None,roi=None):
        K=np.asarray(K);dist=np.asarray(dist);newK=K if newK is None else np.asarray(newK)
        h,w=image.shape[:2];key=(h,w,K.dtype.str,K.tobytes(),dist.dtype.str,dist.tobytes(),newK.dtype.str,newK.tobytes())
        if key not in self.cache:
            a,b=cv2.initUndistortRectifyMap(K,dist,None,newK,(w,h),cv2.CV_16SC2)
            size=a.nbytes+b.nbytes
            while self.cache and self.bytes+size>self.max_bytes:
                _,old=self.cache.popitem(last=False);self.bytes-=old[0].nbytes+old[1].nbytes
            if size<=self.max_bytes:self.cache[key]=(a,b);self.bytes+=size
            self.builds+=1
        else:
            a,b=self.cache[key];self.cache.move_to_end(key)
        if roi is not None:
            l,t,r,bot=roi;a=a[t:bot,l:r];b=b[t:bot,l:r]
        return cv2.remap(image,a,b,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)

    def apply_roi(self,image,K,dist,roi):return self.apply(image,K,dist,K,roi)

_POOL=ThreadPoolExecutor(max_workers=4)
def raster_geometry(ego,row,p,cloud,parallel=True):
    # Keep original float32 matmul, divide, floor and support mask exactly.
    K=p['K'].astype(np.float32).copy();K[:,0]*=ego.RW/p['image_hw'][:,1:2];K[:,1]*=ego.RH/p['image_hw'][:,0:1]
    RT=ego.RT6(p);depth=np.zeros((ego.V,ego.RH,ego.RW),np.float32)
    def one(j):
        cam=cloud@RT[j][:,:3].T+RT[j][:,3];z=cam[:,2];pix=cam@K[j].T
        with np.errstate(divide='ignore',invalid='ignore'):uv=pix[:,:2]/pix[:,2:]
        good=(z>0)&np.isfinite(uv).all(-1)&(uv[:,0]>=0)&(uv[:,0]<ego.RW)&(uv[:,1]>=0)&(uv[:,1]<ego.RH)
        xy=np.floor(uv[good]).astype(np.int64)
        d=zmin(xy[:,1]*ego.RW+xy[:,0],z[good],ego.RH*ego.RW).reshape(ego.RH,ego.RW)
        return j,np.where(np.isfinite(d)&ego.rgb_support(row['recording'],ego.CAMS[j]),d,0)
    jobs=np.flatnonzero(p['view_mask'])
    # Populate support maps serially before workers (no duplicate first-use work).
    for j in jobs:ego.rgb_support(row['recording'],ego.CAMS[j])
    results=_POOL.map(one,jobs) if parallel else map(one,jobs)
    for j,d in results:depth[j]=d
    return dict(K=K,RT=RT,image_hw=np.tile([ego.RH,ego.RW],(ego.V,1)).astype(np.float32),depth_m=depth,depth_valid=depth>0)

def clouds(ego,row):
    """Independent Kinect decoding/transforms, original concatenation/dtype order."""
    from experiments.egobody_storage_v1.dataset import read_depth,_rays,calibration
    calibration(row['recording'])
    def one(cam):
        d=read_depth(row,cam);h,w=d.shape;xyz=_rays(row['recording'],cam,h,w)*d[...,None]
        T=np.asarray(calibration(row['recording'])['cameras'][cam]['depth_to_master']);valid=np.isfinite(d)&(d>=.1)&(d<=8.)
        full=xyz[valid]@T[:3,:3].T+T[:3,3]
        mask=np.zeros_like(valid);mask[::ego.STRIDE,::ego.STRIDE]=True
        sub=xyz[valid&mask]@T[:3,:3].T+T[:3,3]
        return full,sub
    parts=list(_POOL.map(one,row['exo_depth_members']))
    return (np.concatenate([v[0] for v in parts])*100).astype(np.float32),(np.concatenate([v[1] for v in parts])*100).astype(np.float32)
