"""Input-only preparation and pseudo-label batches for the new LOSO run.

The bounding-box depth statistic and finite scene cap are disclosed engineering
choices where the paper is incomplete. Historical geometry is never overwritten.
"""
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from experiments.selfmvgte_paper_v2.common import ROOT, atomic, digest
from cvgte.geometry import ray_frustum_interval
from cvgte.preprocess import canonical_camera, undistort_pixel
from .splits import SCENES

BASE = ROOT / 'outputs/selfmvgte_reproduce_v1'
OUT = BASE / 'inputs_bbox_depth_v1'
POLICY = dict(depth_source='frozen DA3-large-1.1 six-view maps, P geometry cache; no new foundation-model inference',
    alignment='median across views of estimated eye camera-Z / median positive depth inside undistorted head bbox',
    bounds='Eq.7 frustum union intersected with P99 eye-to-DA3-surface Euclidean extent, sampled every8 pixels',
    bounds_disclosure='Finite scene extent is not specified by paper; 2007/2150 strict Eq.7 bounds are infinite. This practical cap is disclosed, not claimed to be author code.',
    depth_disclosure='Paper states head bbox but not its pooling statistic. Median valid bbox depth is fixed before training or test evaluation.',
    candidates='5x5 square tangent rays +/-12deg, 48 distances, independent Eq.8 uniform jitter in train',
    eyes='existing detected mid-eye / bbox(.5,.4) fallback; no GT eye',
    directions='fixed official GaT, equal normalized world-coordinate mean; no W1 corrections',
    head_margin_m=.15, GT_used=False)


def all_rows():
    p = BASE/'loso/Commons/manifest.jsonl'
    audit = json.loads((BASE/'loso/split_audit.json').read_text())
    assert digest(p) == audit['folds']['Commons']['manifest_sha256']
    return [json.loads(x) for x in p.read_text().splitlines()]


def path_for(sid):
    return OUT/'geometry'/(sid.replace('/','__')+'.npz')


def queries(a, sid, seed=42, epoch=0, jitter=False):
    lo,hi = a['distance_interval_m']
    distances = np.broadcast_to(np.linspace(lo,hi,48),(25,48)).copy()
    if jitter:
        h = int.from_bytes(hashlib.sha256(f'{seed}:{epoch}:{sid}'.encode()).digest()[:8],'little')
        distances += np.random.default_rng(h).uniform(-.5,.5,(25,48))*(hi-lo)/47
    return (a['eye_xyz_m'][None,None]+a['rays_world'][:,None]*distances[...,None]).reshape(1200,3).astype(np.float32)


def build(row):
    with np.load(row['geometry_cache_path']) as z:
        a = {k:z[k] for k in z.files}
    if 'source_hash' in a:
        a['parent_source_hash'] = a.pop('source_hash')
    ratios = []
    for i,v in enumerate(row['views']):
        if not a['head_available'][i]:
            continue
        x1,y1,x2,y2 = v['head_bbox_xyxy']
        c = undistort_pixel([[x1,y1],[x2,y1],[x1,y2],[x2,y2]],v,canonical_camera(v,448))
        x1,y1 = np.clip(np.floor(c.min(0)).astype(int),0,448)
        x2,y2 = np.clip(np.ceil(c.max(0)).astype(int),0,448)
        patch = a['depth_m'][i,y1:y2,x1:x2].astype(np.float64)
        ok = np.isfinite(patch)&(patch>0)
        zeye = (a['RT'][i,:,:3]@a['eye_xyz_m']+a['RT'][i,:,3])[2]
        if ok.any() and zeye>0:
            ratios.append(float(zeye/np.median(patch[ok])))
    assert ratios, row['sample_id']
    ratio = float(np.median(ratios))
    # Keep float32 to avoid a second float16 quantization after rescaling.
    a['depth_m'] = a['depth_m'].astype(np.float32)*ratio
    a['depth_alignment_scale'] = np.float32(float(a['depth_alignment_scale'])*ratio)
    intervals = [ray_frustum_interval(a['eye_xyz_m'],a['direction_world'],k,rt,448,448) for k,rt in zip(a['K'],a['RT'])]
    intervals = [x for x in intervals if x is not None]
    assert intervals
    lo = max(.15,min(x[0] for x in intervals));strict_hi = max(x[1] for x in intervals)
    yy,xx = np.mgrid[0:448:8,0:448:8]
    pixel = np.stack([xx,yy,np.ones_like(xx)],-1)
    distances = []
    for i,(k,rt) in enumerate(zip(a['K'],a['RT'])):
        depth = a['depth_m'][i,::8,::8]
        valid = np.isfinite(depth)&(depth>0)
        camera = (pixel@np.linalg.inv(k).T)*depth[...,None]
        world = (camera-rt[:,3])@rt[:,:3]
        distances.extend(np.linalg.norm(world[valid]-a['eye_xyz_m'],axis=-1).tolist())
    cap = float(np.percentile(distances,99));hi = min(strict_hi,cap)
    assert np.isfinite(hi) and hi>lo,(row['sample_id'],lo,hi)
    a['distance_interval_m'] = np.asarray([lo,hi],np.float32)
    a['bbox_depth_scale_relative_to_parent'] = np.float32(ratio)
    return a, dict(scale_ratio=ratio,strict_upper_unbounded=not np.isfinite(strict_hi),
        strict_upper_m=float(strict_hi) if np.isfinite(strict_hi) else None,upper_m=float(hi),cap_m=cap)


def support_count(a, points):
    """Independent numpy/bilinear depth-support check matching grid_sample."""
    c = np.einsum('cij,qj->cqi',a['RT'][:,:,:3],points)+a['RT'][:,:,3][:,None,:]
    h = np.einsum('cij,cqj->cqi',a['K'],c)
    denom = np.where(np.abs(h[:,:,2])<1e-6,1e-6,h[:,:,2])
    uv = h[:,:,:2]/denom[:,:,None]/448
    valid = (c[:,:,2]>0)&(uv>=0).all(-1)&(uv<=1).all(-1)
    # align_corners=False maps normalized edge uv to pixel centres uv*448-.5.
    x,y = uv[:,:,0]*448-.5,uv[:,:,1]*448-.5
    x0,y0 = np.floor(x).astype(np.int64),np.floor(y).astype(np.int64)
    surface = np.zeros_like(x)
    for dx,dy in [(0,0),(0,1),(1,0),(1,1)]:
        xx,yy = x0+dx,y0+dy
        inside=(xx>=0)&(xx<448)&(yy>=0)&(yy<448)
        weight=(1-np.abs(x-xx))*(1-np.abs(y-yy))
        surface += a['depth_m'][np.arange(6)[:,None],np.clip(yy,0,447),np.clip(xx,0,447)]*weight*inside
    return int((valid & np.isfinite(surface) & (surface>0)).any(0).sum())


def prepare():
    import time
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'geometry').mkdir(exist_ok=True)
    policy=dict(policy=POLICY,source_sha256=digest(__file__),split_audit_sha256=digest(BASE/'loso/split_audit.json'),
        geometry_module_sha256=digest(ROOT/'src/cvgte/geometry.py'),preprocess_module_sha256=digest(ROOT/'src/cvgte/preprocess.py'))
    pp=OUT/'protocol.json'
    if pp.exists():
        assert json.loads(pp.read_text())==policy,'input preparation source changed'
    else:
        atomic(pp,policy)
    if (OUT/'prepared.json').exists():
        verify(deep=True);return
    records=[];started=time.time()
    for row in all_rows():
        sid=row['sample_id'];p=path_for(sid);meta=p.with_suffix('.json')
        if p.exists() and meta.exists():
            r=json.loads(meta.read_text())
            assert r['input_protocol_sha256']==digest(pp) and r['cache_sha256']==digest(p)
            assert r['parent_geometry_sha256']==digest(row['geometry_cache_path'])
            assert r['feature_sha256']==digest(row['feature_cache_path'])
        else:
            a,detail=build(row)
            counts=[support_count(a,queries(a,sid,seed,epoch,jitter)) for seed,epoch,jitter in [(42,0,False),(42,1,True),(43,1,True)]]
            assert min(counts)>0,('no_candidate_support',sid,counts)
            with p.with_suffix('.tmp').open('wb') as f:
                np.savez_compressed(f,**a)
            p.with_suffix('.tmp').replace(p)
            r=dict(sample_id=sid,scene=row['scene'],cache_sha256=digest(p),parent_geometry_sha256=digest(row['geometry_cache_path']),
                feature_sha256=digest(row['feature_cache_path']),input_protocol_sha256=digest(pp),support_counts=counts,**detail)
            atomic(meta,r)
        records.append(r)
        if len(records)%100==0:
            atomic(OUT/'progress.json',dict(completed=len(records),total=2150,seconds=time.time()-started))
            print('INPUT_PREPARE',len(records),2150,round(time.time()-started,1),flush=True)
    atomic(OUT/'audit.json',records)
    atomic(OUT/'prepared.json',dict(status='complete',samples=len(records),input_protocol_sha256=digest(pp),
        audit_sha256=digest(OUT/'audit.json'),no_GT_access=True,seconds=time.time()-started))
    print('INPUT_READY',(OUT/'prepared.json').read_text(),flush=True)


def verify(deep=False):
    a=json.loads((OUT/'prepared.json').read_text());p=json.loads((OUT/'protocol.json').read_text())
    assert a['status']=='complete' and a['samples']==2150
    assert a['input_protocol_sha256']==digest(OUT/'protocol.json') and a['audit_sha256']==digest(OUT/'audit.json')
    assert p['source_sha256']==digest(__file__) and p['policy']==POLICY
    assert p['split_audit_sha256']==digest(BASE/'loso/split_audit.json')
    assert p['geometry_module_sha256']==digest(ROOT/'src/cvgte/geometry.py')
    assert p['preprocess_module_sha256']==digest(ROOT/'src/cvgte/preprocess.py')
    if deep:
        by_id={r['sample_id']:r for r in all_rows()}
        for r in json.loads((OUT/'audit.json').read_text()):
            assert r['cache_sha256']==digest(path_for(r['sample_id']))
            assert r['feature_sha256']==digest(by_id[r['sample_id']]['feature_cache_path'])
    return a


@lru_cache(maxsize=64)
def geometry(sid):
    with np.load(path_for(sid)) as z:
        return {k:z[k] for k in z.files}


@lru_cache(maxsize=64)
def features(path):
    with np.load(path) as z:
        return z['semantic']


class Dataset:
    def __init__(self,fold,split,seed=42,evaluation=False):
        assert fold in SCENES and split in ['train','val','test']
        assert split!='test' or evaluation,'test is not a training/selection input'
        p=BASE/'loso'/fold/'manifest.jsonl'
        audit=json.loads((BASE/'loso/split_audit.json').read_text())
        assert digest(p)==audit['folds'][fold]['manifest_sha256']
        self.rows=[r for r in map(json.loads,p.read_text().splitlines()) if r['split']==split]
        self.fold,self.split,self.seed=fold,split,seed
        self.epoch=0;self.jitter=False

    def batch(self,indices,device='cuda'):
        import torch
        xs,ys,ids=[],[],[]
        for i in indices:
            row=self.rows[int(i)];sid=row['sample_id'];a=geometry(sid)
            x={k:a[k].astype(np.float32) for k in ['K','RT','image_hw','scene_scale_m','depth_m']}
            x['semantic']=features(row['feature_cache_path'])
            x['query_xyz_m']=queries(a,sid,self.seed,self.epoch,self.jitter)
            y={k:np.asarray(a[k],dtype=bool if k.endswith('valid') else np.float32)
               for k in ['pseudo_uv','pseudo_location_valid','pseudo_inout','pseudo_inout_valid']}
            assert all(k.startswith('pseudo_') for k in y)
            xs.append(x);ys.append(y);ids.append(sid)
        return ({k:torch.from_numpy(np.stack([x[k] for x in xs])).to(device) for k in xs[0]},
                {k:torch.from_numpy(np.stack([y[k] for y in ys])).to(device) for k in ys[0]},ids)


if __name__=='__main__':
    prepare()
