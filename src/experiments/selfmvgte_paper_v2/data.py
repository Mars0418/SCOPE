import hashlib
import json
from functools import lru_cache
import numpy as np
import torch
from .common import ROOT,OUT,SPLIT,VARIANTS,rows,cache_path

@lru_cache(maxsize=64)
def maps(path):
    with np.load(path,allow_pickle=False) as a:return a['semantic']

@lru_cache(maxsize=128)
def geometry(path):
    with np.load(path,allow_pickle=False) as a:result={k:a[k] for k in a.files}
    result['distance_interval_m']=np.array(finite_bounds()[path],np.float32)
    return result

@lru_cache(maxsize=1)
def finite_bounds():
    return json.loads((OUT/'finite_bounds.json').read_text())['intervals']

def queries(a,sid,seed=42,epoch=0,jitter=False):
    lo,hi=a['distance_interval_m'];distance=np.broadcast_to(np.linspace(lo,hi,48),(25,48)).copy()
    if jitter:
        h=int.from_bytes(hashlib.sha256(f'{seed}:{epoch}:{sid}'.encode()).digest()[:8],'little')
        # Eq.8: independent U(-.5,.5) bin jitter, without undocumented clipping.
        distance+=np.random.default_rng(h).uniform(-.5,.5,(25,48))*(hi-lo)/47
    return (a['eye_xyz_m'][None,None]+a['rays_world'][:,None]*distance[...,None]).reshape(1200,3).astype('float32')

def labels(split):
    assert split in ['train','val','test']
    if split!='test':
        records=[json.loads(x) for x in (SPLIT/f'labels_{split}.jsonl').read_text().splitlines()]
    else:
        from cvgte.evaluation import valid_point
        all2={r['sample_id']:r for r in map(json.loads,(ROOT/'outputs/mvgt_preprocessed_full_v2/labels2d.jsonl').read_text().splitlines())}
        all3={r['sample_id']:r for r in map(json.loads,(ROOT/'outputs/mvgt_preprocessed_full_v2/evaluation_only.jsonl').read_text().splitlines())}
        records=[]
        for row in rows():
            if row['split']!='test':continue
            sid=row['sample_id'];t=valid_point(all3[sid].get('target_3d',{}))
            records.append(dict(all2[sid],target_xyz=t.tolist() if t is not None else [0.,0.,0.],target_valid=t is not None))
    return {r['sample_id']:{k:np.asarray(r[k],dtype=bool if k.endswith('valid') else np.float32)
            *( .01 if k=='target_xyz' else 1) for k in ['uv','location_valid','inout','inout_valid','target_xyz','target_valid']} for r in records}

class Dataset:
    def __init__(self,split,variant,seed=42,evaluation=False):
        assert split!='test' or evaluation,'test labels prohibited during training'
        self.rows=[r for r in rows() if r['split']==split]
        self.split,self.variant,self.seed=split,variant,seed
        self.epoch=0;self.jitter=False;self.labels=labels(split)
        self.teacher=VARIANTS[variant]['teacher']
        self.extra=None
        if self.teacher=='gat_token':
            self.extra={r['sample_id']:r for r in map(json.loads,(OUT/'teacher/pseudo.jsonl').read_text().splitlines())}
            assert set(self.extra)=={r['sample_id'] for r in rows()}

    def batch(self,indices,device='cuda'):
        inputs=[];labels_=[];ids=[]
        for idx in indices:
            row=self.rows[int(idx)];sid=row['sample_id'];a=geometry(str(cache_path(row)))
            x={k:a[k].astype(np.float32) for k in ['K','RT','image_hw','scene_scale_m','depth_m']}
            x['semantic']=maps(row['feature_cache_path'])
            x['query_xyz_m']=queries(a,sid,self.seed,self.epoch,self.jitter)
            y=dict(self.labels[sid])
            y.update({k:np.array(a[k]) for k in ['pseudo_uv','pseudo_location_valid','pseudo_inout','pseudo_inout_valid']})
            if self.extra is not None:
                y.update({k:np.asarray(self.extra[sid][k],dtype=bool if k.endswith('valid') else np.float32) for k in ['pseudo_uv','pseudo_location_valid','pseudo_inout','pseudo_inout_valid']})
            inputs.append(x);labels_.append(y);ids.append(sid)
        x={k:torch.from_numpy(np.stack([a[k] for a in inputs])).to(device) for k in inputs[0]}
        y={k:torch.from_numpy(np.stack([a[k] for a in labels_])).to(device) for k in labels_[0]}
        return x,y,ids
