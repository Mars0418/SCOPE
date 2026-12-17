"""Independent angular surface caches sharing frozen head/GaT/image geometry."""
import json
import shutil
import time
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from cvgte import factorial_inputs as fi, factorial_train as ft
from cvgte.training import atomic_json,file_hash,read_jsonl
from . import sampling

ROOT=fi.ROOT
OUT=ROOT/'outputs/gaze_interaction_v1'
FOLDS=fi.FOLDS
VARIANTS=dict(G01=dict(rounds=0,occlusion=False,direction_weight=0.),
              G02=dict(rounds=2,occlusion=False,direction_weight=1.),
              G03=dict(rounds=2,occlusion=True,direction_weight=1.))
POLICY=dict(variants=VARIANTS,folds=list(FOLDS),seeds=[42,43],formal_runs=24,
    input='original current-six-view Pi3X proposal_cloud and depth, head-box eye, original frozen GaT/W1 fusion',
    sampling=sampling.CONFIG,geometry_fixed=True,training_jitter=False,
    labels='same train/val exports; shared common_localization; pure 3D Gaussian .05 scene scale; no legacy ROI/depth sample gate',
    loss='10*KL(q3d||p)+BCE+direction_weight*(1-cos(aux_direction,GTpoint-input_eye))',
    architecture='128 dimensions, 4 heads, 2 cross-attention/reverse-point-gating blocks; no point coordinate movement',
    occlusion='G03 only: log(.1+.9*sigmoid((.03-(z-depth)/scale)/.03)) attention bias; invalid depth neutral',
    decoders=['global_mean','argmax','local_mean'],primary_decoder='global_mean',
    local_mean='fixed radius .02 scene scale around highest-probability point; no test selection',
    optimizer=dict(name='Adam',lr=1e-4,batch_size=8,epochs=100,patience=10),
    selection='own total validation loss',empty='explicit abstention; all test IDs retained',
    note='G01 matches frozen W7 forward on new candidates; G02 adds interaction AND direction auxiliary objective',
    gpu_concurrency_limit=None)


def source_hashes():
    return {str(p.relative_to(ROOT)):file_hash(p) for p in sorted(Path(__file__).parent.iterdir())
            if p.suffix in ['.py','.cpp','.so']}


def freeze():
    fi.verify();OUT.mkdir(parents=True,exist_ok=True)
    p=dict(policy=POLICY,sources=source_hashes(),parent_protocol=file_hash(fi.OUT/'protocol.json'),
           parent_prepared={f:file_hash(fi.OUT/f/'prepared.json') for f in FOLDS})
    path=OUT/'protocol.json'
    if path.exists():assert json.loads(path.read_text())==p,'Frozen new experiment changed'
    else:
        for rel in p['sources']:
            dest=OUT/'source_snapshot'/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/rel,dest)
        atomic_json(path,p)


def verify(fold=None,prepared=True,deep=False):
    fi.verify(fold);p=json.loads((OUT/'protocol.json').read_text())
    assert p['policy']==POLICY and p['sources']==source_hashes()
    assert p['parent_protocol']==file_hash(fi.OUT/'protocol.json')
    for f in ([fold] if fold else FOLDS):
        assert p['parent_prepared'][f]==file_hash(fi.OUT/f/'prepared.json')
        if prepared:
            a=json.loads((OUT/f/'prepared.json').read_text())
            assert a['status']=='complete' and a['protocol_sha256']==file_hash(OUT/'protocol.json')
            assert a['audit_sha256']==file_hash(OUT/f/'input_audit.jsonl')
            if deep:
                for r in read_jsonl(OUT/f/'input_audit.jsonl'):
                    if r['cache_sha256']:assert r['cache_sha256']==file_hash(cache_path(f,r['sample_id']))
    return p


def cache_path(fold,sid):return OUT/fold/'inputs'/(sid.replace('/','__')+'.npz')


@lru_cache(maxsize=128)
def cached(fold,sid):
    with np.load(cache_path(fold,sid)) as a:return {k:a[k] for k in a.files}


@lru_cache(maxsize=4)
def audit_table(fold):return {r['sample_id']:r for r in read_jsonl(OUT/fold/'input_audit.jsonl')}


def prepare(fold,shard=0,shards=1):
    verify(fold,prepared=False);torch.set_num_threads(2)
    shard_path=OUT/fold/'shards'/f'{shard:03}.jsonl'
    if shard_path.exists():
        for r in read_jsonl(shard_path):
            if r['cache_sha256']:assert file_hash(cache_path(fold,r['sample_id']))==r['cache_sha256']
        return
    rows=ft.ds.rows_for(fold);parent=fi.audit_table(fold);audit=[];start=time.time()
    for i,row in enumerate(rows):
        if i%shards!=shard:continue
        sid=row['sample_id'];p=parent[sid];path=cache_path(fold,sid)
        record=dict(sample_id=sid,split=row['split'],usable=False,reason=None,cache_sha256=None)
        if not p['cache_sha256']:
            record['reason']=p['reason'];audit.append(record);continue
        condition=fi.cached(fold,sid)
        with np.load(row['cache_path']) as z:
            a={k:z[k] for k in ['proposal_cloud','K','RT','image_hw','depth_m','depth_valid']}
        points,ids,meta=sampling.select(a['proposal_cloud'],condition['eye_xyz'],condition['direction_world'],
            condition['distance_interval_m'],float(condition['scene_scale_m']),sid)
        mask=fi.input_mask(points,a) if len(points) else np.zeros(0,bool)
        values=dict(points=points,mask=mask,source_indices=ids)
        if path.exists():
            with np.load(path) as z:assert all(np.array_equal(z[k],v) for k,v in values.items()),'stale partial cache'
        else:fi.npz(path,**values)
        record.update(usable=bool(mask.any()),reason=None if mask.any() else 'no_supported_surface_candidate',
            cache_sha256=file_hash(path),supported=int(mask.sum()),parent_wse_supported=p['wse_supported'],**meta)
        audit.append(record)
        if len(audit)%10==0:print('INTERACTION_PREPARE',fold,shard,len(audit),round(time.time()-start,1),flush=True)
    shard_path.parent.mkdir(parents=True,exist_ok=True)
    ft.w1.jsonl(shard_path,audit)
    print('INTERACTION_SHARD_COMPLETE',fold,shard,len(audit),time.time()-start,flush=True)


def finalize(shards):
  for fold in FOLDS:
    verify(fold,prepared=False)
    records=[r for i in range(shards) for r in read_jsonl(OUT/fold/'shards'/f'{i:03}.jsonl')]
    byid={r['sample_id']:r for r in records};rows=ft.ds.rows_for(fold)
    assert len(byid)==len(records)==len(rows)
    audit=[byid[r['sample_id']] for r in rows]
    for row,record in zip(rows,audit):assert row['split']==record['split']
    ft.w1.jsonl(OUT/fold/'input_audit.jsonl',audit)
    counts={s:dict(total=sum(r['split']==s for r in audit),usable=sum(r['split']==s and r['usable'] for r in audit))
            for s in ['train','val','test']}
    atomic_json(OUT/fold/'prepared.json',dict(status='complete',fold=fold,counts=counts,
        protocol_sha256=file_hash(OUT/'protocol.json'),audit_sha256=file_hash(OUT/fold/'input_audit.jsonl'),
        selected_histogram=np.sum([r['selected_histogram'] for r in audit if r['cache_sha256']],axis=0).tolist(),
        shards=shards))


class Dataset:
    def __init__(self,rows,fold,variant,labels=None):
        self.rows,self.fold,self.variant,self.labels=rows,fold,variant,labels
        self.spec=VARIANTS[variant]
        if labels is not None:assert all(r['split'] in ['train','val'] and labels[r['sample_id']]['split']==r['split'] for r in rows)

    def usable_indices(self):
        a=audit_table(self.fold)
        return np.asarray([i for i,r in enumerate(self.rows) if a[r['sample_id']]['usable']],np.int64)

    def batch(self,indices,device):
        chosen=[self.rows[int(i)] for i in indices];items=[]
        for row in chosen:
            sid=row['sample_id'];c=fi.cached(self.fold,sid);a=ft.ds.arrays(row['cache_path']);s=cached(self.fold,sid)
            x={k:a[k].copy() for k in ['K','RT','image_hw','depth_m','depth_valid']}
            x.update({k:c[k] for k in ft.CONDITION_KEYS})
            x.update(scene_scale_m=c['scene_scale_m'],direction_world=c['direction_world'],
                semantic=ft.ss.store('siglip2',sid)['semantic'],query_xyz_m=s['points'],query_mask=s['mask'])
            assert x['query_mask'].any();items.append(x)
        maximum=max(len(x['query_mask']) for x in items)
        for x in items:
            n=len(x['query_mask']);x['query_xyz_m']=np.pad(x['query_xyz_m'],((0,maximum-n),(0,0)))
            x['query_mask']=np.pad(x['query_mask'],(0,maximum-n),constant_values=False)
        x={k:torch.from_numpy(np.stack([a[k] for a in items])).to(device) for k in items[0]}
        y=None
        if self.labels is not None:
            lab=[ft.label_arrays(self.labels[r['sample_id']]) for r in chosen]
            y={k:torch.from_numpy(np.stack([a[k] for a in lab])).to(device) for k in lab[0]}
        assert not {'target_xyz','uv','inout','common_localization'}&set(x)
        return x,y,[r['sample_id'] for r in chosen]
