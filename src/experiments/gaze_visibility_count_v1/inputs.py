"""Input-only candidate-budget study. Parent sources and caches stay frozen."""
import json
import shutil
import time
from pathlib import Path
from functools import lru_cache
import numpy as np
import torch
from cvgte import factorial_inputs as fi, factorial_train as ft
from cvgte.training import atomic_json,file_hash,read_jsonl
from experiments.gaze_interaction_v1 import inputs as parent, sampling

ROOT=fi.ROOT
OUT=ROOT/'outputs/gaze_visibility_count_v1'
FOLDS=fi.FOLDS
BUDGETS=[50,100,200,300,400,500,600,800,1000,1200]
VARIANTS=dict(V1200=dict(budget=1200,absolute=True,cone=False,rounds=2,occlusion=True,direction_weight=1.))
VARIANTS.update({f'C{n:04}':dict(budget=n,absolute=True,cone=True,rounds=2,occlusion=True,direction_weight=1.) for n in BUDGETS})
POLICY=dict(variants=VARIANTS,folds=list(FOLDS),seeds=[42,43],formal_runs=88,
    baseline='Reuse G03 (8 completed runs), with bitwise model/candidate replay before training',
    input='Frozen G03 six-view Pi3X, head-box eye, GaT/W1 fusion, SigLIP2, 128 dimensions',
    sampling=dict(parent.sampling.CONFIG,budget=BUDGETS,
        comparison='Independent WSE per budget from identical original cloud and deterministic ordering; not prefix/truncation of 1200',
        candidate_count='Requested pre-support budget. Report actual selected/supported counts; never fabricate points'),
    visibility='Same G03 w=.1+.9*sigmoid((.03-(z-depth)/scale)/.03); unknown depth neutral',
    absolute='c_i=mean_heads(sum_views(alpha_iv*w_iv)); LayerNorm(query+c_i*visual_residual). Also w gates per-view in/out visual summary; geometric mass unchanged',
    cone='Our Gaussian adaptation, NOT a Gaze-LLE formula: .02+.98*exp(-theta^2/(2*(15deg)^2)); softplus(existing strength)*log(cone) in gaze-to-point attention each round',
    sources=dict(gazelle='https://github.com/fkryan/gazelle/blob/main/gazelle/model.py',
        paper='https://openaccess.thecvf.com/content/CVPR2025/html/Ryan_Gaze-LLE_Gaze_Target_Estimation_via_Large-Scale_Learned_Encoders_CVPR_2025_paper.html',
        self_mvgte='https://arxiv.org/html/2609.07415v1#S3.SS2',
        finding='Official Gaze-LLE uses head prompts, no explicit soft cone. Self-MVGTE adds a GaT direction token; our angular prior is an engineering adaptation'),
    supervision=parent.POLICY['labels'],loss=parent.POLICY['loss'],
    optimizer=parent.POLICY['optimizer'],selection=parent.POLICY['selection'],
    decoders=parent.POLICY['decoders'],primary_decoder='global_mean',
    statistical_unit='Four-fold macro average for each seed, then mean and population std across seeds',
    common_support='All test IDs preserved; report per-budget rejection and intersection-of-predicted-IDs metrics',
    scheduling='1200-point variants reuse frozen parent caches and pass four-fold GPU smoke before first 16 runs; remaining 72 runs wait for full candidate preparation and GPU preflight',
    concurrency_limit=None)

def source_hashes():
    return {str(p.relative_to(ROOT)):file_hash(p) for p in sorted(Path(__file__).parent.glob('*.py'))}

def freeze():
    parent.verify();OUT.mkdir(parents=True,exist_ok=True)
    p=dict(policy=POLICY,sources=source_hashes(),parent_protocol=file_hash(parent.OUT/'protocol.json'),
        parent_prepared={f:file_hash(parent.OUT/f/'prepared.json') for f in FOLDS},
        baseline={str(x.relative_to(ROOT)):file_hash(x) for f in FOLDS for s in [42,43]
            for x in [parent.OUT/f/f'seed{s}'/'G03'/'best.pt',parent.OUT/f/f'seed{s}'/'G03'/'evaluation/metrics.json']})
    path=OUT/'protocol.json'
    if path.exists():assert json.loads(path.read_text())==p,'Frozen count experiment changed'
    else:
        for rel in p['sources']:
            dest=OUT/'source_snapshot'/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/rel,dest)
        atomic_json(path,p)

def verify(fold=None,prepared=True,deep=False):
    parent.verify(fold);p=json.loads((OUT/'protocol.json').read_text())
    assert p['policy']==POLICY and p['sources']==source_hashes()
    assert p['parent_protocol']==file_hash(parent.OUT/'protocol.json')
    for rel,h in p['baseline'].items():assert file_hash(ROOT/rel)==h
    for f in ([fold] if fold else FOLDS):
        assert p['parent_prepared'][f]==file_hash(parent.OUT/f/'prepared.json')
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

def prepare_one(fold,row):
    sid=row['sample_id'];p=parent.audit_table(fold)[sid];path=cache_path(fold,sid)
    record=dict(sample_id=sid,split=row['split'],usable=False,reason=p['reason'],cache_sha256=None,budgets={})
    if not p['cache_sha256']:return record
    condition=fi.cached(fold,sid)
    with np.load(row['cache_path']) as z:a={k:z[k] for k in ['proposal_cloud','K','RT','image_hw','depth_m','depth_valid']}
    values={}
    for n in BUDGETS:
        if n==1200:
            s=parent.cached(fold,sid);points,ids,mask=s['points'],s['source_indices'],s['mask']
            meta={k:p[k] for k in ['pool','selected','shortfall','selected_histogram','angle_bins_degrees']}
            assert np.array_equal(points,a['proposal_cloud'][ids])
        else:
            points,ids,meta=sampling.select(a['proposal_cloud'],condition['eye_xyz'],condition['direction_world'],
                condition['distance_interval_m'],float(condition['scene_scale_m']),sid,n)
            mask=fi.input_mask(points,a) if len(points) else np.zeros(0,bool)
        values.update({f'points_{n}':points,f'mask_{n}':mask,f'ids_{n}':ids})
        record['budgets'][str(n)]=dict(meta,usable=bool(mask.any()),supported=int(mask.sum()),
            reason=None if mask.any() else 'no_supported_surface_candidate')
    if path.exists():
        with np.load(path) as z:assert all(np.array_equal(z[k],v) for k,v in values.items()),'stale partial cache'
    else:fi.npz(path,**values)
    record.update(usable=True,reason=None,cache_sha256=file_hash(path))
    return record

def prepare(fold,shard=0,shards=16):
    verify(fold,prepared=False);torch.set_num_threads(2)
    path=OUT/fold/'shards'/f'{shard:03}.jsonl'
    if path.exists():
        for r in read_jsonl(path):
            if r['cache_sha256']:assert file_hash(cache_path(fold,r['sample_id']))==r['cache_sha256']
        return
    rows=ft.ds.rows_for(fold);records=[];start=time.time()
    for i,row in enumerate(rows):
        if i%shards!=shard:continue
        records.append(prepare_one(fold,row))
        if len(records)%10==0:print('COUNT_PREPARE',fold,shard,len(records),time.time()-start,flush=True)
    path.parent.mkdir(parents=True,exist_ok=True);ft.w1.jsonl(path,records)
    print('COUNT_SHARD_COMPLETE',fold,shard,len(records),time.time()-start,flush=True)

def finalize(shards):
    for fold in FOLDS:
        verify(fold,prepared=False)
        records=[r for i in range(shards) for r in read_jsonl(OUT/fold/'shards'/f'{i:03}.jsonl')]
        byid={r['sample_id']:r for r in records};rows=ft.ds.rows_for(fold)
        assert len(byid)==len(records)==len(rows)
        audit=[byid[r['sample_id']] for r in rows]
        assert all(r['split']==a['split'] for r,a in zip(rows,audit))
        ft.w1.jsonl(OUT/fold/'input_audit.jsonl',audit)
        counts={str(n):{s:dict(total=sum(r['split']==s for r in audit),
            usable=sum(r['split']==s and r['budgets'].get(str(n),{}).get('usable',False) for r in audit),
            supported_quantiles=np.quantile([r['budgets'][str(n)]['supported'] for r in audit if r['split']==s and r['budgets']], [0,.5,1]).tolist())
            for s in ['train','val','test']} for n in BUDGETS}
        atomic_json(OUT/fold/'prepared.json',dict(status='complete',fold=fold,counts=counts,
            protocol_sha256=file_hash(OUT/'protocol.json'),audit_sha256=file_hash(OUT/fold/'input_audit.jsonl'),shards=shards))

class Dataset(parent.Dataset):
    def __init__(self,rows,fold,variant,labels=None):
        self.rows,self.fold,self.variant,self.labels=rows,fold,variant,labels
        self.spec=VARIANTS[variant]
        if labels is not None:assert all(r['split'] in ['train','val'] and labels[r['sample_id']]['split']==r['split'] for r in rows)

    def usable_indices(self):
        if self.spec['budget']==1200:
            a=parent.audit_table(self.fold)
            return np.asarray([i for i,r in enumerate(self.rows) if a[r['sample_id']]['usable']],np.int64)
        a=audit_table(self.fold);n=str(self.spec['budget'])
        return np.asarray([i for i,r in enumerate(self.rows) if a[r['sample_id']]['budgets'].get(n,{}).get('usable',False)],np.int64)

    def batch(self,indices,device):
        chosen=[self.rows[int(i)] for i in indices];items=[];n=self.spec['budget']
        for row in chosen:
            sid=row['sample_id'];c=fi.cached(self.fold,sid);a=ft.ds.arrays(row['cache_path'])
            if n==1200:
                base=parent.cached(self.fold,sid);s={f'points_{n}':base['points'],f'mask_{n}':base['mask']}
            else:s=cached(self.fold,sid)
            x={k:a[k].copy() for k in ['K','RT','image_hw','depth_m','depth_valid']}
            x.update({k:c[k] for k in ft.CONDITION_KEYS})
            x.update(scene_scale_m=c['scene_scale_m'],direction_world=c['direction_world'],
                semantic=ft.ss.store('siglip2',sid)['semantic'],query_xyz_m=s[f'points_{n}'],query_mask=s[f'mask_{n}'])
            assert x['query_mask'].any();items.append(x)
        maximum=max(len(x['query_mask']) for x in items)
        for x in items:
            size=len(x['query_mask']);x['query_xyz_m']=np.pad(x['query_xyz_m'],((0,maximum-size),(0,0)))
            x['query_mask']=np.pad(x['query_mask'],(0,maximum-size),constant_values=False)
        x={k:torch.from_numpy(np.stack([a[k] for a in items])).to(device) for k in items[0]}
        y=None
        if self.labels is not None:
            lab=[ft.label_arrays(self.labels[r['sample_id']]) for r in chosen]
            y={k:torch.from_numpy(np.stack([a[k] for a in lab])).to(device) for k in lab[0]}
        assert not {'target_xyz','uv','inout','common_localization'}&set(x)
        return x,y,[r['sample_id'] for r in chosen]
