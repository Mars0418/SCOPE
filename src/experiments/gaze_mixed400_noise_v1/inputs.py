"""Fixed, paired, input-only Gaussian jitter of the frozen mixed WSE400 points."""
import os,json,hashlib,shutil,time
from pathlib import Path
from functools import lru_cache
import numpy as np
import torch
from cvgte import factorial_inputs as fi,factorial_train as ft
from cvgte.training import atomic_json,file_hash,read_jsonl
from experiments.gaze_mixed400_best3d_v1 import inputs as baseline
parent=baseline.parent
ROOT=baseline.ROOT
LEVEL=os.environ.get('MVGT_NOISE_LEVEL','N025')
FRACTIONS={'N025':.0025,'N050':.005}
assert LEVEL in FRACTIONS
SIGMA=FRACTIONS[LEVEL]
OUT=ROOT/'outputs/gaze_mixed400_noise_v1'/LEVEL
FOLD='mixed';FOLDS=[FOLD];NODES=['gpu03','gpu07'];SEEDS=[42,43]
VARIANTS=baseline.VARIANTS
PREPARED=OUT/FOLD/'prepared.json'
POLICY=dict(baseline.POLICY,seeds=SEEDS,formal_runs=2,allowed_nodes=NODES,global_gpu_limit=16,
    initialization='Fresh training seeds42/43, paired with baseline; no finetuning',
    amendment='2026-10-23: only perturb frozen WSE400 candidate xyz; recompute input support and all point-dependent model/target quantities',
    input_cache='Frozen mixed400 candidate identities and split; independent jitter cache',
    sampling=dict(parent.POLICY['sampling'],noise=dict(level=LEVEL,sigma_fraction=SIGMA,
        distribution='isotropic per-axis normal; radial displacement capped at 3*sigma',
        seed='sha256(mixed400-noise-v1:20261023:sample_id), shared across noise levels and training seeds',
        scope='fixed train/validation/test inputs; unchanged across epochs; no GT used',
        surface='points may leave the surface and original cone boundary; no re-snapping, replacement or extra points')),
    scheduling='Four independent one-GPU workers in one four-GPU gpu07 allocation; no artificial two-GPU limit')
rows=baseline.rows
supervision_labels=baseline.supervision_labels
split_audit=baseline.split_audit

def sources():return {str(p.relative_to(ROOT)):file_hash(p) for p in sorted(Path(__file__).parent.glob('*.py'))}
def freeze():
    baseline.verify();OUT.mkdir(parents=True,exist_ok=True)
    p=dict(policy=POLICY,sources=sources(),baseline_protocol=file_hash(baseline.OUT/'protocol.json'),parent_prepared=file_hash(parent.OUT/FOLD/'prepared.json'))
    path=OUT/'protocol.json'
    if path.exists():assert json.loads(path.read_text())==p,'noise protocol changed'
    else:
        for rel in p['sources']:
            dest=OUT/'source_snapshot'/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/rel,dest)
        atomic_json(path,p)

def verify(fold=FOLD,prepared=True,deep=False):
    assert fold==FOLD
    baseline.verify()
    p=json.loads((OUT/'protocol.json').read_text())
    assert p['policy']==POLICY and p['sources']==sources()
    assert p['baseline_protocol']==file_hash(baseline.OUT/'protocol.json')
    assert p['parent_prepared']==file_hash(parent.OUT/FOLD/'prepared.json')
    if prepared:
        a=json.loads(PREPARED.read_text())
        assert a['status']=='complete' and a['protocol_sha256']==file_hash(OUT/'protocol.json')
        assert a['audit_sha256']==file_hash(OUT/FOLD/'input_audit.jsonl')
        if deep:
            for row in read_jsonl(OUT/FOLD/'input_audit.jsonl'):assert row['cache_sha256']==file_hash(cache_path(row['sample_id']))
    return p

def perturb(points,scale,sid,fraction=SIGMA):
    points=np.asarray(points,np.float32)
    seed=int.from_bytes(hashlib.sha256(('mixed400-noise-v1:20261023:'+sid).encode()).digest()[:8],'little')
    noise=np.random.default_rng(seed).standard_normal(points.shape)
    norm=np.linalg.norm(noise,axis=1,keepdims=True)
    noise*=np.minimum(1.,3./np.maximum(norm,1e-30))
    return (points+noise*(float(scale)*fraction)).astype(np.float32)

def cache_path(sid):return OUT/FOLD/'inputs'/(sid.replace('/','__')+'.npz')
@lru_cache(maxsize=128)
def cached(fold,sid):
    c=dict(parent.cached(fold,sid))
    with np.load(cache_path(sid)) as z:c.update({k:z[k] for k in z.files})
    return c
@lru_cache(maxsize=1)
def audit_table(fold=FOLD):return {r['sample_id']:r for r in read_jsonl(OUT/FOLD/'input_audit.jsonl')}

def prepare():
    verify(prepared=False);torch.set_num_threads(2)
    if PREPARED.exists():verify(deep=True);return
    records=[];start=time.time()
    for row in rows():
        sid=row['sample_id'];c=parent.cached(FOLD,sid)
        assert parent.audit_table()[sid]['cache_sha256']==file_hash(parent.cache_path(sid))
        base=c['points'];scale=float(c['scene_scale_m']);points=perturb(base,scale,sid)
        a=ft.ds.arrays(row['cache_path']);mask=fi.input_mask(points,a)
        assert points.shape==base.shape and len(points)<=400 and np.isfinite(points).all()
        distances=np.linalg.norm(points-base,axis=1)
        assert distances.max()<=3*SIGMA*scale+1e-3
        assert np.array_equal(perturb(base,scale,sid,0),base)
        path=cache_path(sid);values=dict(points=points,mask=mask,source_indices=c['source_indices'])
        if path.exists():
            with np.load(path) as z:assert all(np.array_equal(z[k],v) for k,v in values.items())
        else:fi.npz(path,**values)
        records.append(dict(sample_id=sid,split=row['split'],scene=row['scene'],cache_sha256=file_hash(path),
            usable=bool(mask.any()),supported=int(mask.sum()),parent_supported=int(c['mask'].sum()),
            reason=None if mask.any() else 'no_supported_jittered_candidate',count=len(points),sigma_cm=SIGMA*scale,
            mean_displacement_cm=float(distances.mean()),max_displacement_cm=float(distances.max())))
        if len(records)%100==0:print('NOISE_PREPARE',LEVEL,len(records),round(time.time()-start,1),flush=True)
    ft.w1.jsonl(OUT/FOLD/'input_audit.jsonl',records)
    counts={s:dict(total=sum(r['split']==s for r in records),usable=sum(r['split']==s and r['usable'] for r in records)) for s in ['train','val','test']}
    atomic_json(PREPARED,dict(status='complete',counts=counts,audit_sha256=file_hash(OUT/FOLD/'input_audit.jsonl'),protocol_sha256=file_hash(OUT/'protocol.json'),
        sigma_cm_min_median_max=np.quantile([r['sigma_cm'] for r in records],[0,.5,1]).tolist(),
        mean_displacement_cm=float(np.mean([r['mean_displacement_cm'] for r in records]))))
    print('NOISE_READY',LEVEL,counts,flush=True)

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
            x.update(scene_scale_m=c['scene_scale_m'],direction_world=c['direction_world'],semantic=ft.ss.store('siglip2',sid)['semantic'],query_xyz_m=c['points'],query_mask=c['mask'])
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
