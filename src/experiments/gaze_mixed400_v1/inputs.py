"""Frozen pooled 80/10/10 split with freshly sampled angular WSE400."""
import json
import shutil
import time
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from cvgte import factorial_inputs as fi, factorial_train as ft
from cvgte.training import atomic_json,file_hash,read_jsonl
from experiments.mvgt_mixed_split_v1 import inputs as split
from experiments.gaze_visibility_count_v1 import inputs as original
from experiments.gaze_interaction_v1 import sampling

ROOT=fi.ROOT
OUT=ROOT/'outputs/gaze_mixed400_v1'
FOLDS=['mixed']
FOLD='mixed'
NODES=['gpu01','gpu03']
SEEDS=[42,43]
SHARDS=16
VARIANTS={'C0400':dict(original.VARIANTS['C0400'])}
POLICY=dict(variants=VARIANTS,seeds=SEEDS,formal_runs=2,
    split='Reuse frozen pooled split seed42 from mvgt_mixed_split_v1: 1720 train, 215 val, 215 test',
    split_unit='complete synchronized six-view frame; all four scenes mixed; neighboring frames and subjects may overlap',
    model='Unchanged C0400: 128 channels, absolute visibility, Gaussian soft cone, two bidirectional interaction rounds',
    input='Original six-view Pi3X, head-box eye, GaT/W1 fusion with NEW TRAIN-only r0 from mixed split',
    sampling=dict(sampling.CONFIG,budget=400,regenerate='Original cloud + mixed split direction; never reuse old fold-conditioned candidates'),
    initialization='Fresh seed42/43; no checkpoint finetuning',
    loss=original.POLICY['loss'],supervision=original.POLICY['supervision'],
    optimizer=original.POLICY['optimizer'],selection='minimum validation total loss, matching C0400; patience10',
    validation_reporting='epoch0 and each epoch: loss, 3D distance, 2D distance, in/out AP; metrics do not select test checkpoint',
    decoders=['global_mean','argmax','local_mean'],primary_decoder='global_mean',units='cm',
    reporting='Pooled 215 test frames per seed, plus per-scene metrics; seed mean/population std. Not leave-one-scene-out four-fold macro.',
    allowed_nodes=NODES,global_gpu_limit=2,
    scheduling='Shared account scheduler lock, full existing batch barrier before GPU preflight, then two one-GPU seed jobs')

rows=split.rows
supervision_labels=split.supervision_labels

def sources():
    return {str(p.relative_to(ROOT)):file_hash(p) for p in sorted(Path(__file__).parent.glob('*.py'))}

def split_audit():
    manifest=rows();ids={s:{r['sample_id'] for r in manifest if r['split']==s} for s in ['train','val','test']}
    assert [len(ids[s]) for s in ids]==[1720,215,215]
    assert len({r['sample_id'] for r in manifest})==len(manifest)==2150
    assert not (ids['train']&ids['val'] or ids['train']&ids['test'] or ids['val']&ids['test'])
    # Check the complete synchronized frames by their actual six source image paths.
    images={s:{v['image'] for r in manifest if r['split']==s for v in r['views']} for s in ids}
    assert all(len(r['views'])==6 for r in manifest)
    assert not (images['train']&images['val'] or images['train']&images['test'] or images['val']&images['test'])
    labels=supervision_labels(FOLD,[r for r in manifest if r['split']!='test'])
    assert set(labels)==ids['train']|ids['val'] and not set(labels)&ids['test']
    p=split.verify(prepared=True)
    raw=ft.w1.raw_table()
    norm=np.concatenate([np.linalg.norm(raw[sid]['raw'],axis=1) for sid in sorted(ids['train'])])
    assert float(np.median(norm))==p['r0']
    return dict(json.loads((split.OUT/'split_audit.json').read_text()),
        image_overlap=0,trainval_labels=len(labels),test_labels_in_training=0,
        train_only_r0_verified=True,r0=p['r0'])

def freeze():
    split.verify(prepared=True);original.verify()
    OUT.mkdir(parents=True,exist_ok=True)
    p=dict(policy=POLICY,sources=sources(),split_protocol=file_hash(split.OUT/'protocol.json'),
        split_prepared=file_hash(split.DATA/'prepared.json'),manifest_sha256=file_hash(split.DATA/'manifest.jsonl'),
        model_parent_protocol=file_hash(original.OUT/'protocol.json'),split_audit=split_audit())
    path=OUT/'protocol.json'
    if path.exists():assert json.loads(path.read_text())==p,'Frozen mixed400 experiment changed'
    else:
        for rel in p['sources']:
            dest=OUT/'source_snapshot'/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/rel,dest)
        atomic_json(path,p);atomic_json(OUT/'split_audit.json',p['split_audit'])

def verify(fold=FOLD,prepared=True,deep=False):
    assert fold==FOLD
    split.verify(prepared=True);original.verify()
    p=json.loads((OUT/'protocol.json').read_text())
    assert p['policy']==POLICY and p['sources']==sources()
    assert p['split_protocol']==file_hash(split.OUT/'protocol.json')
    assert p['split_prepared']==file_hash(split.DATA/'prepared.json')
    assert p['manifest_sha256']==file_hash(split.DATA/'manifest.jsonl')
    assert p['model_parent_protocol']==file_hash(original.OUT/'protocol.json')
    if prepared:
        a=json.loads((OUT/FOLD/'prepared.json').read_text())
        assert a['status']=='complete' and a['protocol_sha256']==file_hash(OUT/'protocol.json')
        assert a['audit_sha256']==file_hash(OUT/FOLD/'input_audit.jsonl')
        if deep:
            for r in read_jsonl(OUT/FOLD/'input_audit.jsonl'):
                assert r['cache_sha256']==file_hash(cache_path(r['sample_id']))
    return p

def cache_path(sid):return OUT/FOLD/'inputs'/(sid.replace('/','__')+'.npz')

@lru_cache(maxsize=128)
def cached(fold,sid):
    assert fold==FOLD
    c=dict(split.cached(fold,sid))
    with np.load(cache_path(sid)) as z:c.update({k:z[k] for k in z.files})
    return c

@lru_cache(maxsize=1)
def audit_table(fold=FOLD):
    assert fold==FOLD
    return {r['sample_id']:r for r in read_jsonl(OUT/FOLD/'input_audit.jsonl')}

def prepare_one(row):
    sid=row['sample_id'];c=split.cached(FOLD,sid)
    assert split.audit_table()[sid]['cache_sha256']==file_hash(split.cache_path(sid))
    with np.load(row['cache_path']) as z:a={k:z[k] for k in ['proposal_cloud','K','RT','image_hw','depth_m','depth_valid']}
    points,ids,meta=sampling.select(a['proposal_cloud'],c['eye_xyz'],c['direction_world'],
        c['distance_interval_m'],float(c['scene_scale_m']),sid,budget=400)
    mask=fi.input_mask(points,a) if len(points) else np.zeros(0,bool)
    assert len(points)<=400 and np.array_equal(points,a['proposal_cloud'][ids])
    values=dict(points=points,mask=mask,source_indices=ids)
    path=cache_path(sid)
    if path.exists():
        with np.load(path) as z:assert all(np.array_equal(z[k],v) for k,v in values.items())
    else:fi.npz(path,**values)
    return dict(sample_id=sid,split=row['split'],scene=row['scene'],cache_sha256=file_hash(path),
        usable=bool(mask.any()),supported=int(mask.sum()),reason=None if mask.any() else 'no_supported_surface_candidate',**meta)

def prepare(shard):
    verify(prepared=False);torch.set_num_threads(2)
    path=OUT/FOLD/'shards'/f'{shard:02}.jsonl'
    if path.exists():
        for r in read_jsonl(path):assert r['cache_sha256']==file_hash(cache_path(r['sample_id']))
        return
    records=[];start=time.time()
    for row in rows()[shard::SHARDS]:
        records.append(prepare_one(row))
        if len(records)%10==0:print('MIX400_PREPARE',shard,len(records),time.time()-start,flush=True)
    ft.w1.jsonl(path,records);print('MIX400_SHARD_COMPLETE',shard,len(records),flush=True)

def finalize():
    verify(prepared=False)
    records=[r for i in range(SHARDS) for r in read_jsonl(OUT/FOLD/'shards'/f'{i:02}.jsonl')]
    table={r['sample_id']:r for r in records};manifest=rows()
    assert len(records)==len(table)==len(manifest)==2150
    ordered=[table[r['sample_id']] for r in manifest]
    for row,a in zip(manifest,ordered):
        assert row['split']==a['split'] and a['cache_sha256']==file_hash(cache_path(row['sample_id']))
    ft.w1.jsonl(OUT/FOLD/'input_audit.jsonl',ordered)
    counts={s:dict(total=sum(r['split']==s for r in ordered),usable=sum(r['split']==s and r['usable'] for r in ordered),
        supported_quantiles=np.quantile([r['supported'] for r in ordered if r['split']==s],[0,.5,1]).tolist())
        for s in ['train','val','test']}
    atomic_json(OUT/FOLD/'prepared.json',dict(status='complete',counts=counts,
        audit_sha256=file_hash(OUT/FOLD/'input_audit.jsonl'),protocol_sha256=file_hash(OUT/'protocol.json')))
    print('MIX400_READY',counts,flush=True)

class Dataset:
    def __init__(self,rows,fold,variant,labels=None):
        assert fold==FOLD
        self.rows,self.fold,self.variant,self.labels=rows,fold,variant,labels
        self.spec=VARIANTS[variant]
        if labels is not None:assert all(r['split'] in ['train','val'] and labels[r['sample_id']]['split']==r['split'] for r in rows)

    def usable_indices(self):
        a=audit_table(self.fold)
        return np.asarray([i for i,r in enumerate(self.rows) if a[r['sample_id']]['usable']],np.int64)

    def batch(self,indices,device):
        chosen=[self.rows[int(i)] for i in indices];items=[]
        for row in chosen:
            sid=row['sample_id'];c=cached(self.fold,sid);a=ft.ds.arrays(row['cache_path'])
            x={k:a[k].copy() for k in ['K','RT','image_hw','depth_m','depth_valid']}
            x.update({k:c[k] for k in ft.CONDITION_KEYS})
            x.update(scene_scale_m=c['scene_scale_m'],direction_world=c['direction_world'],
                semantic=ft.ss.store('siglip2',sid)['semantic'],query_xyz_m=c['points'],query_mask=c['mask'])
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
