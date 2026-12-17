"""Strict full-coverage cache loader; target labels never enter model inputs."""
import hashlib
from functools import lru_cache
import numpy as np
import torch
from .common import cache_path,extraction_signature

INPUT_KEYS = ('semantic','depth_m','depth_valid','K','RT','image_hw','scene_scale_m',
              'eye_xyz_m','direction_world','view_available','head_available')
PSEUDO_KEYS = ('pseudo_uv','pseudo_location_valid','pseudo_inout','pseudo_inout_valid')

@lru_cache(maxsize=8)
def load_cache(path):
    with np.load(path,allow_pickle=False) as src:
        a = {k:src[k] for k in INPUT_KEYS+PSEUDO_KEYS+('rays_world','distance_interval_m','sample_id','extraction_signature')}
    expected = {'semantic':(5,1024,32,32),'depth_m':(5,448,448),'depth_valid':(5,448,448),
                'K':(5,3,3),'RT':(5,3,4),'image_hw':(5,2),'eye_xyz_m':(3,),
                'direction_world':(3,),'view_available':(5,),'head_available':(5,),
                'rays_world':(25,3),'distance_interval_m':(2,),'pseudo_uv':(5,2),
                'pseudo_location_valid':(5,),'pseudo_inout':(5,),'pseudo_inout_valid':(5,)}
    for k,shape in expected.items():
        if a[k].shape != shape:
            raise ValueError(f'cache_shape:{k}:{a[k].shape}!={shape}')
    for k in ('K','RT','image_hw','eye_xyz_m','direction_world','rays_world','distance_interval_m','scene_scale_m'):
        if not np.isfinite(a[k]).all():
            raise ValueError('nonfinite_cache:'+k)
    available = a['view_available'].astype(bool)
    if not available.any():
        raise ValueError('no_available_view')
    if not np.isfinite(a['semantic'][available]).all():
        raise ValueError('nonfinite_available_semantic')
    if not np.isfinite(a['depth_m'][available]).all():
        raise ValueError('nonfinite_available_depth')
    if a['scene_scale_m'].size != 1 or float(a['scene_scale_m'].reshape(-1)[0])<=0:
        raise ValueError('invalid_scene_scale')
    a['scene_scale_m'] = np.float32(a['scene_scale_m'].reshape(-1)[0])
    if (a['image_hw']<=0).any():
        raise ValueError('invalid_image_size')
    if not np.allclose(np.linalg.norm(a['rays_world'],axis=-1),1.,atol=1e-4):
        raise ValueError('nonunit_candidate_ray')
    if not np.isclose(np.linalg.norm(a['direction_world']),1.,atol=1e-4):
        raise ValueError('nonunit_initial_direction')
    for key in ('pseudo_location_valid','pseudo_inout_valid'):
        if (a[key].astype(bool)&~available).any():
            raise ValueError('teacher_label_in_missing_view:'+key)
    if not np.isfinite(a['pseudo_uv']).all() or not np.isfinite(a['pseudo_inout']).all():
        raise ValueError('nonfinite_teacher_label')
    if ((a['pseudo_inout']<0)|(a['pseudo_inout']>1)).any():
        raise ValueError('teacher_probability_out_of_range')
    return a

def queries(a,sid,seed=42,epoch=0,jitter=False):
    lo,hi = np.asarray(a['distance_interval_m'],dtype=np.float64)
    if not np.isfinite([lo,hi]).all() or hi<=lo:
        raise ValueError('invalid_distance_interval')
    distance = np.broadcast_to(np.linspace(lo,hi,48),(25,48)).copy()
    if jitter:
        key = int.from_bytes(hashlib.sha256(f'{seed}:{epoch}:{sid}'.encode()).digest()[:8],'little')
        distance += np.random.default_rng(key).uniform(-.5,.5,(25,48))*(hi-lo)/47
    return (a['eye_xyz_m'][None,None]+a['rays_world'][:,None]*distance[...,None]).reshape(1200,3).astype(np.float32)

def evaluation_labels(a,label):
    target = np.asarray(label['target_xyz'],np.float32)
    if target.shape!=(3,) or not np.isfinite(target).all() or not bool(label.get('target_valid',True)):
        raise ValueError('invalid_surface_target')
    camera = np.einsum('cij,j->ci',a['RT'][...,:3],target)+a['RT'][...,3]
    projected = np.einsum('cij,cj->ci',a['K'],camera)
    denominator = projected[:,2:3]
    denominator = np.where(np.abs(denominator)<1e-6,1e-6,denominator)
    uv = projected[:,:2]/denominator/a['image_hw'][:,[1,0]]
    available = a['view_available'].astype(bool)
    inside = available & (camera[:,2]>0) & (uv>=0).all(-1) & (uv<=1).all(-1)
    return dict(target_xyz=target,target_valid=np.bool_(True),uv=uv.astype(np.float32),
                location_valid=inside,inout=inside.astype(np.float32),inout_valid=available)

class Dataset:
    def __init__(self,split,mode='pseudo',seed=42,evaluation=False,rows=None):
        if split not in ('train','val','test'):
            raise ValueError('unknown_split:'+str(split))
        if split=='test' and not evaluation:
            raise ValueError('test_labels_prohibited_during_training')
        if mode not in ('pseudo','gt3d'):
            raise ValueError('unknown_supervision:'+str(mode))
        from .inputs import load_inputs,load_labels
        self.rows = list(load_inputs(split) if rows is None else rows)
        self.labels = load_labels(split)
        self.split,self.mode,self.variant,self.seed = split,mode,mode,int(seed)
        self.epoch,self.jitter = 0,False
        self.extraction_signature = extraction_signature()
        ids = [row['sample_id'] for row in self.rows]
        if not ids or len(ids)!=len(set(ids)):
            raise ValueError('empty_or_duplicate_dataset')
        missing = sorted(set(ids)-set(self.labels))
        if missing:
            raise ValueError(f'missing_labels:{len(missing)}:{missing[:3]}')
        if any(row.get('split',split)!=split for row in self.rows):
            raise ValueError('cross_split_row')

    def __len__(self):
        return len(self.rows)

    def batch(self,indices,device='cuda'):
        inputs,labels,ids = [],[],[]
        for index in indices:
            row = self.rows[int(index)];sid = row['sample_id']
            try:
                a = load_cache(str(cache_path(sid)))
                if str(a['sample_id'])!=sid:
                    raise ValueError('cache_sample_id_mismatch')
                if str(a['extraction_signature'])!=self.extraction_signature:
                    raise ValueError('cache_extraction_signature_mismatch')
                if not np.allclose(a['eye_xyz_m'],row['eye_device_master_m'],rtol=0,atol=1e-6):
                    raise ValueError('cache_device_eye_mismatch')
                x = {k:np.asarray(a[k]) for k in INPUT_KEYS}
                x['query_xyz_m'] = queries(a,sid,self.seed,self.epoch,self.jitter)
                y = evaluation_labels(a,self.labels[sid])
                y.update({k:np.asarray(a[k]) for k in PSEUDO_KEYS})
                inputs.append(x);labels.append(y);ids.append(sid)
            except Exception as exc:
                raise RuntimeError(f'input_failure:{sid}:{exc}') from exc
        if not ids:
            raise ValueError('empty_batch')
        x = {k:torch.from_numpy(np.stack([row[k] for row in inputs])).to(device) for k in inputs[0]}
        y = {k:torch.from_numpy(np.stack([row[k] for row in labels])).to(device) for k in labels[0]}
        return x,y,ids
