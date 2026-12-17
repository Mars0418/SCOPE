"""N025 fixed surface-point jitter on frozen leave-one-scene-out WSE400 inputs."""
import os,json,shutil,time
from pathlib import Path
from functools import lru_cache
from collections import Counter
import numpy as np
import torch
from cvgte import factorial_inputs as fi,factorial_train as ft
from cvgte.training import atomic_json,file_hash,read_jsonl
from experiments.gaze_visibility_count_v1 import inputs as parent
from experiments.gaze_mixed400_noise_v1.inputs import perturb
from experiments.gaze_mixed400_best3d_v1 import inputs as mixed
ROOT=fi.ROOT;BASE=ROOT/'outputs/gaze_noise400_loso_v1'
FOLDS=list(fi.FOLDS);FOLD=os.environ.get('MVGT_LOSO_FOLD','Commons');assert FOLD in FOLDS
OUT=BASE/FOLD;PREPARED=OUT/'prepared.json';SEEDS=[42,43];SIGMA=.0025
VARIANTS={'C0400':dict(parent.VARIANTS['C0400'])}
POLICY=dict(variants=VARIANTS,seeds=SEEDS,formal_runs=8,folds=FOLDS,
    split='Frozen original leave-one-scene-out manifests; held-out scene only in test, other scenes retain original train/val split',
    inputs='Original six-view Pi3X, head-box eye, frozen GaT/SigLIP2; per-fold training-only r0 and original per-fold WSE400 candidates',
    initialization='Fresh same seed42/43 as prior C0400; never fine-tune a mixed-scene checkpoint',
    noise=dict(sigma_fraction=SIGMA,distribution='isotropic Gaussian clipped to radial norm 3 sigma',
        seed='sha256(mixed400-noise-v1:20261023:sample_id), same function as mixed N025',
        scope='Fixed train/val/test candidate coordinates, shared across model seeds/epochs, input-only no GT',
        candidates='400 budget, unchanged source identities; may move off surface, no re-snapping or synthetic extra candidates'),
    model='C0400:128 dimensions/4 heads/2 interaction rounds/absolute visibility/15deg Gaussian soft cone',
    loss='10 KL(q3D||p) + BCE_inout + (1-cos(aux,GT-eye)); q sigma=.05S; spatial supervision common_localization mask unchanged',
    optimizer=dict(name='Adam',lr=1e-4,batch_size=8,epochs=100,patience=10),
    selection=mixed.POLICY['selection'],early_stopping=mixed.POLICY['early_stopping'],
    checkpoints=['best_3d.pt','best_loss.pt','last.pt'],decoders=['global_mean','argmax','local_mean'],primary_decoder='global_mean',
    reporting='Per seed equal-weight four-scene macro average then mean/population std across seeds; keep all test IDs and abstentions',
    caveat='Historical C0400 four-fold baseline selected by validation loss; current run changes selection to validation3D as well as noise. Previously viewed test scenes are not a new untouched final test.',
    allowed_nodes=['gpu03','gpu07'],global_gpu_limit=16,units='cm')
supervision_labels=ft.supervision_labels

def rows():return ft.ds.rows_for(FOLD)
def sources():return {str(p.relative_to(ROOT)):file_hash(p) for p in sorted(Path(__file__).parent.glob('*.py'))}
def dependencies():
    paths=[ROOT/'src/experiments/gaze_mixed400_best3d_v1'/n for n in ['run.py','selection.py']]
    paths += [ROOT/'src/experiments/gaze_mixed400_noise_v1/inputs.py']
    return {str(p.relative_to(ROOT)):file_hash(p) for p in paths}

def split_audit():
    manifest=rows();ids={s:{r['sample_id'] for r in manifest if r['split']==s} for s in ['train','val','test']}
    assert len(set.union(*ids.values()))==len(manifest)
    assert not(ids['train']&ids['val'] or ids['train']&ids['test'] or ids['val']&ids['test'])
    assert all((r['scene']==FOLD)==(r['split']=='test') for r in manifest)
    assert all(len(r['views'])==6 for r in manifest)
    images={s:{v['image'] for r in manifest if r['split']==s for v in r['views']} for s in ids}
    assert not(images['train']&images['val'] or images['train']&images['test'] or images['val']&images['test'])
    labels=supervision_labels(FOLD,[r for r in manifest if r['split']!='test'])
    assert set(labels)==ids['train']|ids['val'] and not set(labels)&ids['test']
    raw=ft.w1.raw_table()
    norms=np.concatenate([np.linalg.norm(raw[sid]['raw'],axis=1) for sid in sorted(ids['train'])])
    r0=float(np.median(norms));p=json.loads((fi.OUT/FOLD/'prepared.json').read_text())
    assert r0==p['r0']==ft.w1.protocol(FOLD)['r0']
    return dict(fold=FOLD,counts={s:len(v) for s,v in ids.items()},scene_counts={s:dict(Counter(r['scene'] for r in manifest if r['split']==s)) for s in ids},
        heldout_scene_absent_from_training_validation=True,image_overlap=0,test_labels_in_training=0,train_only_r0=r0)

def freeze():
    parent.verify(FOLD);OUT.mkdir(parents=True,exist_ok=True)
    audit=split_audit()
    p=dict(policy=POLICY,sources=sources(),dependencies=dependencies(),fold=FOLD,
        parent_protocol=file_hash(parent.OUT/'protocol.json'),parent_prepared=file_hash(parent.OUT/FOLD/'prepared.json'),
        manifest_sha256=file_hash(ft.ds.fold_dir(FOLD)/'manifest.jsonl'),
        labels_sha256={s:file_hash(fi.OUT/FOLD/('labels_'+s+'.jsonl')) for s in ['train','val']},split_audit=audit)
    path=OUT/'protocol.json'
    if path.exists():assert json.loads(path.read_text())==p,'Frozen LOSO protocol changed'
    else:
        for rel in dict(p['sources'],**p['dependencies']):
            dest=OUT/'source_snapshot'/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/rel,dest)
        atomic_json(path,p);atomic_json(OUT/'split_audit.json',audit)
    return p

def verify(fold=FOLD,prepared=True,deep=False):
    assert fold==FOLD;parent.verify(fold)
    p=json.loads((OUT/'protocol.json').read_text())
    assert p['policy']==POLICY and p['sources']==sources() and p['dependencies']==dependencies()
    assert p['parent_protocol']==file_hash(parent.OUT/'protocol.json')
    assert p['parent_prepared']==file_hash(parent.OUT/fold/'prepared.json')
    assert p['manifest_sha256']==file_hash(ft.ds.fold_dir(fold)/'manifest.jsonl')
    for s,h in p['labels_sha256'].items():assert h==file_hash(fi.OUT/fold/('labels_'+s+'.jsonl'))
    if prepared:
        a=json.loads(PREPARED.read_text());assert a['status']=='complete' and a['protocol_sha256']==file_hash(OUT/'protocol.json')
        assert a['audit_sha256']==file_hash(OUT/'input_audit.jsonl')
        if deep:
            for r in read_jsonl(OUT/'input_audit.jsonl'):
                if r['cache_sha256']:assert r['cache_sha256']==file_hash(cache_path(r['sample_id']))
    return p

def cache_path(sid):return OUT/'inputs'/(sid.replace('/','__')+'.npz')
@lru_cache(maxsize=128)
def cached(fold,sid):
    assert fold==FOLD;c=dict(fi.cached(fold,sid))
    with np.load(cache_path(sid)) as z:c.update({k:z[k] for k in z.files})
    return c
@lru_cache(maxsize=1)
def audit_table(fold=FOLD):
    assert fold==FOLD
    return {r['sample_id']:r for r in read_jsonl(OUT/'input_audit.jsonl')}

def prepare():
    verify(prepared=False);torch.set_num_threads(2)
    if PREPARED.exists():verify(deep=True);return
    records=[];start=time.time()
    pa=parent.audit_table(FOLD);geometry=fi.audit_table(FOLD)
    for row in rows():
        sid=row['sample_id'];src=pa[sid]
        rec=dict(sample_id=sid,split=row['split'],scene=row['scene'],cache_sha256=None,usable=False,supported=0,reason=None)
        if not src['cache_sha256'] or not geometry[sid]['cache_sha256']:
            rec['reason']=src['reason'] or geometry[sid]['reason'];records.append(rec);continue
        assert src['cache_sha256']==file_hash(parent.cache_path(FOLD,sid))
        assert geometry[sid]['cache_sha256']==file_hash(fi.cache_path(FOLD,sid))
        c=fi.cached(FOLD,sid);original=parent.cached(FOLD,sid);base=original['points_400'];scale=float(c['scene_scale_m'])
        points=perturb(base,scale,sid,SIGMA)
        a=ft.ds.arrays(row['cache_path']);mask=fi.input_mask(points,a) if len(points) else np.zeros(0,bool)
        assert points.shape==base.shape and len(points)<=400 and np.isfinite(points).all()
        distances=np.linalg.norm(points-base,axis=1)
        assert not len(points) or distances.max()<=3*SIGMA*scale+1e-3
        values=dict(points=points,mask=mask,source_indices=original['ids_400'])
        path=cache_path(sid)
        if path.exists():
            with np.load(path) as z:assert all(np.array_equal(z[k],v) for k,v in values.items())
        else:fi.npz(path,**values)
        rec.update(cache_sha256=file_hash(path),usable=bool(mask.any()),supported=int(mask.sum()),
            parent_supported=int(original['mask_400'].sum()),reason=None if mask.any() else 'no_supported_jittered_candidate',
            count=len(points),sigma_cm=SIGMA*scale,mean_displacement_cm=float(distances.mean()) if len(points) else None)
        records.append(rec)
        if len(records)%100==0:print('LOSO_PREPARE',FOLD,len(records),round(time.time()-start,1),flush=True)
    ft.w1.jsonl(OUT/'input_audit.jsonl',records)
    counts={s:dict(total=sum(r['split']==s for r in records),usable=sum(r['split']==s and r['usable'] for r in records)) for s in ['train','val','test']}
    atomic_json(PREPARED,dict(status='complete',counts=counts,audit_sha256=file_hash(OUT/'input_audit.jsonl'),protocol_sha256=file_hash(OUT/'protocol.json'),
        sigma_cm_min_median_max=np.quantile([r['sigma_cm'] for r in records if 'sigma_cm' in r],[0,.5,1]).tolist(),
        mean_displacement_cm=float(np.mean([r['mean_displacement_cm'] for r in records if r.get('mean_displacement_cm') is not None]))))
    print('LOSO_INPUTS_READY',FOLD,counts,flush=True)

class Dataset:
    def __init__(self,rows,fold,variant,labels=None):
        assert fold==FOLD
        self.rows,self.fold,self.variant,self.labels=rows,fold,variant,labels;self.spec=VARIANTS[variant]
        if labels is not None:assert all(r['split'] in ['train','val'] and labels[r['sample_id']]['split']==r['split'] and r['scene']!=fold for r in rows)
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
