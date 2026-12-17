"""CPU input/protocol audit for the prior experiment; no supervision values used."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from cvgte.training import read_jsonl,atomic_json,file_hash
from cvgte.xyz_data import input_cache
from cvgte.xyz_prior_data import cached_prior

ROOT=Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project');BASE=ROOT/'outputs/dino_xyz_v1';OUT=ROOT/'outputs/dino_xyz_prior_gt_v1';PRIOR=ROOT/'outputs/gazelle_prior_v1'
original=read_jsonl(BASE/'manifest.jsonl');records=read_jsonl(PRIOR/'manifest.jsonl')
assert [r['sample_id'] for r in original]==[r['sample_id'] for r in records]
assert [r['split'] for r in original]==[r['split'] for r in records]
assert [r['cache_path'] for r in original]==[r['cache_path'] for r in records]
metadata=json.loads((PRIOR/'provenance.json').read_text());hashes={};missing=0;valid_views=0
heat_min=1.;heat_max=0.;prob_min=1.;prob_max=0.
for row in records:
    inp=input_cache(row['cache_path']);prior=cached_prior(row['prior_cache_path'])
    expected=inp['head_valid']&inp['view_valid']
    assert prior['heatmap'].shape==(6,64,64) and prior['inout_probability'].shape==(6,) and prior['prior_valid'].shape==(6,)
    assert np.array_equal(prior['prior_valid'],expected)
    assert np.all(prior['heatmap'][~expected]==0) and np.all(prior['inout_probability'][~expected]==0)
    assert np.isfinite(prior['heatmap']).all() and np.isfinite(prior['inout_probability']).all()
    assert 0<=prior['heatmap'].min()<=prior['heatmap'].max()<=1
    assert 0<=prior['inout_probability'].min()<=prior['inout_probability'].max()<=1
    with np.load(row['prior_cache_path'],allow_pickle=False) as archive:assert str(archive['provenance_digest'])==metadata['digest']
    hashes[row['sample_id']]=file_hash(row['prior_cache_path'])
    missing+=int((~expected).sum());valid_views+=int(expected.sum())
    heat_min=min(heat_min,float(prior['heatmap'].min()));heat_max=max(heat_max,float(prior['heatmap'].max()))
    prob_min=min(prob_min,float(prior['inout_probability'].min()));prob_max=max(prob_max,float(prior['inout_probability'].max()))
initial=torch.load(OUT/'initial_state.pt',map_location='cpu',weights_only=True)['state_dict']
baseline=torch.load(BASE/'initial_state.pt',map_location='cpu',weights_only=True)['state_dict']
assert all(torch.equal(v,initial[k]) for k,v in baseline.items())
assert not initial['prior_encoder.2.weight'].count_nonzero() and not initial['prior_encoder.2.bias'].count_nonzero()
result=dict(status='complete',samples=len(records),counts={s:sum(r['split']==s for r in records) for s in ('train','val','test')},
    original_manifest_sha256=file_hash(BASE/'manifest.jsonl'),new_manifest_sha256=file_hash(PRIOR/'manifest.jsonl'),
    same_sample_ids_order_split_and_dino_cache=True,baseline_initial_parameters_exactly_preserved=True,
    prior_residual_initially_zero=True,prior_valid_only_input_head_view_flags=True,missing_head_views=missing,valid_prior_views=valid_views,
    heatmap_range=[heat_min,heat_max],inout_probability_range=[prob_min,prob_max],
    all_prior_cache_sha256=hashes,cache_collection_sha256=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest(),
    note='DINO/image/head/camera inputs only; real GT label hashes and loss masks are locked by comparison.json. Occlusion is not a model-input mask.')
atomic_json(OUT/'protocol_audit.json',result)
print(json.dumps({k:v for k,v in result.items() if k!='all_prior_cache_sha256'}),flush=True)
