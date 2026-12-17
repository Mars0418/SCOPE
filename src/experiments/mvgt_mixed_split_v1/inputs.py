"""New split and train-only direction statistics; original geometry and recipes."""
import json
import shutil
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from cvgte import factorial_inputs as fi, factorial_train as ft
from cvgte import direction_swap_experiment as ds, semantic_study as ss, w_series as w1
from cvgte.training import atomic_json, file_hash, read_jsonl
from cvgte.w8_gt2d_supervision import legacy_geometry

ROOT = fi.ROOT
OUT = ROOT / 'outputs/mvgt_mixed_split_v1'
FOLD = 'mixed'
DATA = OUT / FOLD
NODES = ['gpu01', 'gpu03']
SHARDS = 16
VARIANTS = {v: fi.VARIANTS[v] for v in ['F01', 'F08']}
POLICY = dict(variants=VARIANTS, training_seeds=[42], split_seed=42,
    split='pool four scenes, sort sample_id, numpy default_rng(42) permutation; first 80% train, next 10% val, remainder test',
    ratios=[.8, .1, .1], unit='one complete synchronized six-view sample',
    scene_stratification=False, subject_grouping=False, temporal_grouping=False,
    interpretation='within pooled scenes; subject/nearby-frame overlap across splits is allowed',
    population='all 2150 existing shard samples, no label-based resampling or removal',
    geometry='reuse immutable per-sample six-view geometry, head-box eye and radial interval',
    direction='same frozen GaT, look-at and W1 fusion; recompute r0 using NEW TRAIN inputs only',
    candidates='same circular ray/WSE recipes, count budget1200, seed42, no jitter; regenerated for new r0',
    models='original F01 old scorer and F08 128-channel new scorer; no soft occlusion',
    optimizer=dict(name='Adam', learning_rate=1e-4, batch_size=8, epochs=100, patience=10),
    loss='unchanged original factorial loss: 10 KL + BCE',
    checkpoint='minimum validation total loss; no test-based selection',
    reporting='epoch0 validation and per-epoch validation 3D/2D/AP are observational only',
    units='cm', allowed_nodes=NODES, training_runs=2)


def rows():
    return read_jsonl(DATA / 'manifest.jsonl')


def sources():
    return {str(p.relative_to(ROOT)): file_hash(p) for p in sorted(Path(__file__).parent.glob('*.py'))}


def freeze():
    fi.verify()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'protocol.json'
    if path.exists():
        verify(); return
    original = sorted(ds.shard_rows(), key=lambda r: r['sample_id'])
    assert len(original) == len({r['sample_id'] for r in original}) == 2150
    order = np.random.default_rng(42).permutation(len(original))
    ntrain, nval = int(.8 * len(original)), int(.1 * len(original))
    split = {int(i): s for s, indices in [('train', order[:ntrain]), ('val', order[ntrain:ntrain+nval]),
                                         ('test', order[ntrain+nval:])] for i in indices}
    manifest = [dict(r, split=split[i]) for i, r in enumerate(original)]
    w1.jsonl(DATA / 'manifest.jsonl', manifest)
    raw = w1.raw_table()
    training = [r for r in manifest if r['split'] == 'train']
    norms = np.concatenate([np.linalg.norm(raw[r['sample_id']]['raw'], axis=1) for r in training])
    assert np.isfinite(norms).all() and (norms > 0).all()
    r0 = float(np.median(norms))
    # Export supervision only after the split has been fixed. Test labels are not exported.
    allowed = {r['sample_id'] for r in manifest if r['split'] != 'test'}
    l2 = ds.train_labels()
    l3 = {r['sample_id']: ds.valid_point(r.get('target_3d', {}))
          for r in read_jsonl(ds.V2 / 'evaluation_only.jsonl') if r['sample_id'] in allowed}
    for s in ['train', 'val']:
        labels = []
        for r in manifest:
            if r['split'] != s: continue
            sid = r['sample_id']; target = l3.get(sid); l = l2[sid]
            labels.append(dict(sample_id=sid, split=s,
                **{k:l[k] for k in ['uv', 'location_valid', 'inout', 'inout_valid']},
                target_xyz=target.tolist() if target is not None else [0., 0., 0.],
                target_valid=target is not None, common_localization=target is not None and any(l['location_valid'])))
        w1.jsonl(DATA / ('labels_' + s + '.jsonl'), labels)
    ids = {s: {r['sample_id'] for r in manifest if r['split'] == s} for s in ['train','val','test']}
    assert not (ids['train'] & ids['val'] or ids['train'] & ids['test'] or ids['val'] & ids['test'])
    groups = {s: {(r['scene'], r['subject']) for r in manifest if r['split'] == s} for s in ids}
    audit = dict(counts={s:len(v) for s,v in ids.items()},
        scenes={s:dict(Counter(r['scene'] for r in manifest if r['split']==s)) for s in ids},
        subject_groups={s:len(v) for s,v in groups.items()},
        subject_group_overlap={a+'_'+b:len(groups[a]&groups[b]) for a,b in [('train','val'),('train','test'),('val','test')]},
        sample_overlap=0, multiview_samples_kept_intact=all(len(r['views'])==6 for r in manifest))
    atomic_json(OUT/'split_audit.json', audit)
    hashes = sources()
    protocol = dict(policy=POLICY, sources=hashes, r0=r0, r0_samples=len(training),
        manifest_sha256=file_hash(DATA/'manifest.jsonl'), split_audit_sha256=file_hash(OUT/'split_audit.json'),
        labels_sha256={s:file_hash(DATA/('labels_'+s+'.jsonl')) for s in ['train','val']},
        parent_protocol_sha256=file_hash(fi.OUT/'protocol.json'),
        source_label_sha256={n:file_hash(ds.V2/n) for n in ['labels2d.jsonl','evaluation_only.jsonl']})
    for rel in hashes:
        dest=OUT/'source_snapshot'/rel; dest.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(ROOT/rel,dest)
    atomic_json(path, protocol)
    print('MIXED_FROZEN', json.dumps(audit), 'r0', r0, flush=True)


def verify(fold=FOLD, prepared=False):
    assert fold == FOLD
    fi.verify()
    p = json.loads((OUT/'protocol.json').read_text())
    assert p['policy'] == POLICY and p['sources'] == sources(), 'Frozen mixed experiment changed'
    assert p['parent_protocol_sha256'] == file_hash(fi.OUT/'protocol.json')
    assert p['manifest_sha256'] == file_hash(DATA/'manifest.jsonl')
    for s,h in p['labels_sha256'].items(): assert h == file_hash(DATA/('labels_'+s+'.jsonl'))
    if prepared:
        a=json.loads((DATA/'prepared.json').read_text())
        assert a['status']=='complete' and a['protocol_sha256']==file_hash(OUT/'protocol.json')
        assert a['audit_sha256']==file_hash(DATA/'input_audit.jsonl')
    return p


def cache_path(sid):
    return DATA/'inputs'/(sid.replace('/','__')+'.npz')


def prepare(shard):
    p=verify(); torch.set_num_threads(2); raw=w1.raw_table(); started=time.time()
    selected=rows()[shard::SHARDS]; records=[]
    for index,row in enumerate(selected):
        sid=row['sample_id']; old=fi.audit_table(row['scene'])[sid]
        old_path=fi.cache_path(row['scene'],sid)
        assert old['cache_sha256']==file_hash(old_path)
        # Eye and interval are independent of the old training split. Reuse their verified geometry.
        c=fi.cached(row['scene'],sid); eye=c['eye_xyz']; scale=float(c['scene_scale_m']); interval=c['distance_interval_m']
        # The compact training loader intentionally omits proposal_cloud.
        with np.load(row['cache_path']) as z:
            a={k:z[k] for k in ['K','RT','image_hw','depth_m','depth_valid','proposal_cloud']}
        with np.load(row['feature_cache_path']) as z: gat=z['camera_directions_gat']; head=z['head_available']
        direction,views,cancellation=w1.fuse_views(row['views'],gat,head,a['RT'],eye,np.linalg.norm(raw[sid]['raw'],axis=1),p['r0'])
        rays=fi.round_rays(direction)
        centers,widths,counts=fi.surface_proposals(eye,rays,a['proposal_cloud'],scale,interval)
        params=dict(eye_xyz_m=eye,rays_world=rays,distance_interval_m=interval,points_per_ray=48,
                    surface_centers=centers,surface_widths=widths,surface_counts=counts)
        ray,fallback=fi.queries(params,sid,'surface_mixed',0,42,False)
        assert fi.round_inside(ray,eye,direction,interval,1e-4).all()
        original_ids=np.flatnonzero(fi.round_inside(a['proposal_cloud'],eye,direction,interval,0))
        points,local_ids,meta=fi.sw.select_surface(a['proposal_cloud'][original_ids],eye,direction,fi.HALF_ANGLE,interval,scale,sid)
        source_ids=original_ids[local_ids]
        assert np.array_equal(points,a['proposal_cloud'][source_ids])
        rm=fi.input_mask(ray,a); wm=fi.input_mask(points,a) if len(points) else np.zeros(0,bool)
        condition=fi.head_condition(row,eye,direction,a['RT'],views)
        path=cache_path(sid)
        fi.npz(path,**condition,scene_scale_m=np.float32(scale),distance_interval_m=interval,
            direction_world=direction.astype(np.float32),ray_points=ray,ray_mask=rm,
            wse_points=points,wse_mask=wm,wse_source_indices=source_ids)
        records.append(dict(sample_id=sid,split=row['split'],scene=row['scene'],cache_sha256=file_hash(path),
            original_geometry_input_sha256=old['cache_sha256'],ray_selected=len(ray),wse_selected=len(points),
            ray_supported=int(rm.sum()),wse_supported=int(wm.sum()),ray_usable=bool(rm.any()),wse_usable=bool(wm.any()),
            reason=None,ray_reason=None if rm.any() else 'no_supported_ray_candidate',
            wse_reason=None if wm.any() else 'no_supported_surface_candidate',cancellation=bool(cancellation),
            fallback_rays=int(fallback),wse=meta))
        if index%10==0: print('MIXED_PREPARE',shard,index+1,len(selected),round(time.time()-started,1),flush=True)
    w1.jsonl(DATA/f'audit_shard_{shard:02}.jsonl',records)
    print('MIXED_SHARD_COMPLETE',shard,len(records),flush=True)


def finalize():
    verify(); manifest=rows(); records=[r for i in range(SHARDS) for r in read_jsonl(DATA/f'audit_shard_{i:02}.jsonl')]
    byid={r['sample_id']:r for r in records}
    assert len(records)==len(byid)==len(manifest)
    ordered=[byid[r['sample_id']] for r in manifest]
    for row,a in zip(manifest,ordered):
        assert row['split']==a['split'] and a['cache_sha256']==file_hash(cache_path(row['sample_id']))
    w1.jsonl(DATA/'input_audit.jsonl',ordered)
    counts={s:dict(total=sum(r['split']==s for r in ordered),
        **{k:sum(r['split']==s and r[k] for r in ordered) for k in ['ray_usable','wse_usable']}) for s in ['train','val','test']}
    atomic_json(DATA/'prepared.json',dict(status='complete',counts=counts,audit_sha256=file_hash(DATA/'input_audit.jsonl'),
        protocol_sha256=file_hash(OUT/'protocol.json')))
    print('MIXED_PREPARED',json.dumps(counts),flush=True)


@lru_cache(maxsize=1)
def audit_table(fold=FOLD):
    assert fold==FOLD
    return {r['sample_id']:r for r in read_jsonl(DATA/'input_audit.jsonl')}


@lru_cache(maxsize=128)
def cached(fold,sid):
    assert fold==FOLD
    with np.load(cache_path(sid)) as z: return {k:z[k].copy() for k in z.files}


def supervision_labels(fold,selected):
    assert fold==FOLD and all(r['split'] in ['train','val'] for r in selected)
    wanted={r['sample_id']:r['split'] for r in selected}
    labels={r['sample_id']:r for s in sorted(set(wanted.values())) for r in read_jsonl(DATA/('labels_'+s+'.jsonl')) if r['sample_id'] in wanted}
    assert labels.keys()==wanted.keys() and all(r['split']==wanted[sid] for sid,r in labels.items())
    return labels


class Dataset(ft.Dataset):
    def usable_indices(self):
        audit=audit_table(self.fold)
        return np.asarray([i for i,r in enumerate(self.rows) if audit[r['sample_id']][self.spec['sampler']+'_usable']],dtype=np.int64)

    def batch(self,indices,device):
        chosen=[self.rows[int(i)] for i in indices]; items=[]
        for row in chosen:
            sid=row['sample_id']; c=cached(self.fold,sid); a=ds.arrays(row['cache_path'])
            x={k:a[k].copy() for k in ['K','RT','image_hw','depth_m','depth_valid']}
            x.update({k:c[k] for k in ft.CONDITION_KEYS}); x['scene_scale_m']=c['scene_scale_m']
            x['semantic']=ss.store('siglip2',sid)['semantic']
            x['query_xyz_m']=c[self.spec['sampler']+'_points']; x['query_mask']=c[self.spec['sampler']+'_mask']
            assert x['query_mask'].any(); items.append(x)
        maximum=max(len(x['query_mask']) for x in items)
        for x in items:
            n=len(x['query_mask']); x['query_xyz_m']=np.pad(x['query_xyz_m'],((0,maximum-n),(0,0)))
            x['query_mask']=np.pad(x['query_mask'],(0,maximum-n),constant_values=False)
        tensors={k:torch.from_numpy(np.stack([x[k] for x in items])).to(device) for k in items[0]}
        labels=None
        if self.labels is not None:
            lab=[ft.label_arrays(self.labels[r['sample_id']]) for r in chosen]
            labels={k:torch.from_numpy(np.stack([r[k] for r in lab])).to(device) for k in lab[0]}
            labels.update(legacy_geometry(tensors))
            assert torch.equal(labels['legacy_valid'].any(1),tensors['query_mask'])
        if self.spec['scorer']=='new': tensors.pop('depth_m'); tensors.pop('depth_valid')
        assert not {'target_xyz','uv','inout','common_localization'} & set(tensors)
        return tensors,labels,[r['sample_id'] for r in chosen]
