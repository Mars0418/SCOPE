"""DA3-only new geometry; original full DINO maps and public teacher are reused."""
import argparse
import json
import time
import traceback
import numpy as np
from .common import ROOT,OUT,rows,atomic,digest,cache_path
from .bootstrap import geometry

def make(row,network):
    import cv2
    from cvgte.geometry import depth_alignment,ray_frustum_interval,project
    a=geometry(row);size=448;images=[];cameras=[]
    for i,v in enumerate(row['views']):
        raw=cv2.imread(v['image']);assert raw is not None,v['image']
        raw=cv2.cvtColor(raw,cv2.COLOR_BGR2RGB)
        small=cv2.resize(raw,(size,size),interpolation=cv2.INTER_AREA)
        images.append(cv2.undistort(small,a['K'][i],np.asarray(v['distortion']),None,a['K'][i]))
        cameras.append(dict(K=a['K'][i],RT=a['RT'][i],width=size,height=size))
    poses=np.tile(np.eye(4,dtype=np.float32),(6,1,1));poses[:,:3]=a['RT']
    prediction=network.infer(images,poses,a['K'])
    assert prediction.intrinsics is not None
    yy,xx=np.mgrid[:size,:size];pixels=np.stack([xx,yy,np.ones_like(xx)],-1)
    depth=[]
    for i,d in enumerate(prediction.depth):
        p=pixels@(np.asarray(prediction.intrinsics[i])@np.linalg.inv(a['K'][i])).T
        depth.append(cv2.remap(np.asarray(d,np.float32),(p[...,0]/p[...,2]).astype('float32'),
                              (p[...,1]/p[...,2]).astype('float32'),cv2.INTER_LINEAR))
    depth=np.asarray(depth);eye_depth=[]
    for i in range(6):
        pixel,z=project(a['eye_xyz_m'],a['K'][i],a['RT'][i]);x,y=np.round(pixel).astype(int)
        eye_depth.append(float(depth[i,y,x]) if a['head_available'][i] and z>0 and 0<=x<size and 0<=y<size else np.nan)
    factor=depth_alignment(a['eye_xyz_m'],cameras,eye_depth);depth*=factor
    valid=np.isfinite(depth)&(depth>0);depth=np.where(valid,depth,0)
    lo,hi=a['distance_interval_m'];a['frustum_was_unbounded']=np.bool_(not np.isfinite(hi))
    if not np.isfinite(hi):
        # Paper omits this case. Bound only infinite per-camera intervals by
        # camera-Z P99 of aligned DA3 surfaces; no target labels are consulted.
        intervals=[]
        for i,c in enumerate(cameras):
            interval=ray_frustum_interval(a['eye_xyz_m'],a['direction_world'],c['K'],c['RT'],size,size)
            if interval is None:continue
            l,h=interval
            if not np.isfinite(h):
                far=np.percentile(depth[i][valid[i]],99)
                z0=(c['RT'][:,:3]@a['eye_xyz_m']+c['RT'][:,3])[2]
                slope=(c['RT'][:,:3]@a['direction_world'])[2]
                if slope>1e-8:h=(far-z0)/slope
                else:continue
            if h>max(.15,l):intervals.append((l,h))
        assert intervals,'no_finite_DA3_frustum_interval'
        lo=max(.15,min(x[0] for x in intervals));hi=max(x[1] for x in intervals)
    assert np.isfinite(hi) and hi>lo,(lo,hi)
    a['distance_interval_m']=np.array([lo,hi],np.float32)
    a['depth_m']=depth.astype(np.float16);a['depth_valid']=valid;a['depth_alignment_scale']=np.float32(factor)
    with np.load(row['feature_cache_path'],allow_pickle=False) as old:
        a['pseudo_uv']=old['pseudo_uv'];a['pseudo_inout']=old['pseudo_inout']
    a['pseudo_inout_valid']=a['head_available'].copy()
    a['pseudo_location_valid']=filter_pseudo(a,a['pseudo_uv'],a['pseudo_inout'])
    return a

def filter_pseudo(a,uv,inside):
    from cvgte.geometry import project
    valid=a['head_available']&(inside>=.5)
    for i in range(6):
        p0,z0=project(a['eye_xyz_m'],a['K'][i],a['RT'][i])
        p1,z1=project(a['eye_xyz_m']+.01*a['scene_scale_m']*a['direction_world'],a['K'][i],a['RT'][i])
        u=p1-p0;v=uv[i]*448-p0
        if z0<=0 or z1<=0 or np.linalg.norm(u)<1e-8 or np.linalg.norm(v)<1e-8:
            valid[i]=False;continue
        angle=np.rad2deg(np.arccos(np.clip(u@v/(np.linalg.norm(u)*np.linalg.norm(v)),-1,1)))
        valid[i]&=angle<=30
    return valid

def run(shard,limit=0):
    import torch
    from cvgte.adapters import MultiViewDepth
    assert torch.cuda.is_available();torch.set_num_threads(2)
    network=MultiViewDepth(ROOT)
    dest=OUT/'geometry';dest.mkdir(exist_ok=True)
    chosen=rows()[shard::2]
    if limit:chosen=chosen[:limit]
    done=0;failed=[];start=time.time()
    source_hash=digest(__file__)+digest(__import__('experiments.selfmvgte_paper_v1.bootstrap',fromlist=['x']).__file__)
    for row in chosen:
        path=cache_path(row)
        try:
            if path.exists():
                with np.load(path) as a:assert str(a['source_hash'])==source_hash,'changed_preparation_source'
            else:
                a=make(row,network)
                with path.with_suffix('.part').open('wb') as f:np.savez_compressed(f,**a,source_hash=np.asarray(source_hash))
                path.with_suffix('.part').replace(path)
            done+=1
        except Exception as e:
            failed.append(dict(sample_id=row['sample_id'],error=str(e),traceback=traceback.format_exc()))
            print('FAILED',json.dumps(failed[-1]),flush=True)
        if done%10==0 or failed:
            atomic(OUT/f'prepare_{shard}.json',dict(ready=done,total=len(chosen),failed=failed,seconds=time.time()-start,limited=limit))
            print('PREPARE',shard,done,len(chosen),'FAILED',len(failed),'SECONDS',round(time.time()-start),flush=True)
    atomic(OUT/f'prepare_{shard}.json',dict(status='complete' if not failed else 'failed',ready=done,total=len(chosen),failed=failed,seconds=time.time()-start,limited=limit))
    assert not failed,failed

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--shard',type=int,choices=[0,1],required=True);p.add_argument('--limit',type=int,default=0)
    a=p.parse_args();run(a.shard,a.limit)
