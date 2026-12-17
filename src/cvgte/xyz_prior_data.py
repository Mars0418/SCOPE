"""Shared frozen original GazeLLE heatmap cache; no gaze GT is read here."""
import hashlib
import json
import os
import sys
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .adapters import asset_paths
from .training import atomic_json, file_hash, read_jsonl
from .xyz_data import DirectDataset, input_cache, INPUT_KEYS

PRIOR_FIELDS = ('heatmap','inout_probability','prior_valid')


class FeatureBackbone(nn.Module):
    def get_dimension(self): return 1024
    def get_out_size(self,size): return (32,32)
    def forward(self,features): return features


class CachedOriginalGazelle:
    def __init__(self,root,device='cuda'):
        root=Path(root)
        sys.path.insert(0,str(root/'src/vendor/gazelle'))
        from gazelle.model import GazeLLE
        assets=asset_paths(root,['gazelle'])
        self.model=GazeLLE(FeatureBackbone(),inout=True)
        checkpoint=torch.load(assets['gazelle'],map_location='cpu',weights_only=True)
        if set(checkpoint)!=set(self.model.state_dict()):
            raise RuntimeError('Original GazeLLE decoder checkpoint keys are not exact')
        self.model.load_state_dict(checkpoint,strict=True)
        self.model.requires_grad_(False).eval().to(device)
        self.device=device

    @torch.inference_mode()
    def infer(self,semantic,boxes,valid):
        heat=np.zeros((len(valid),64,64),np.float16)
        probability=np.zeros(len(valid),np.float32)
        indices=np.flatnonzero(valid)
        if len(indices):
            features=torch.from_numpy(semantic[indices].astype(np.float32)).to(self.device)
            output=self.model(dict(images=features,bboxes=[[boxes[i].tolist()] for i in indices]))
            for j,index in enumerate(indices):
                heat[index]=output['heatmap'][j][0].float().cpu().numpy().astype(np.float16)
                probability[index]=float(output['inout'][j][0])
        return dict(heatmap=heat,inout_probability=probability,prior_valid=np.asarray(valid,bool))


def cache_path(output,sample_id):
    return Path(output)/'cache'/(sample_id.replace('/','__')+'.npz')


def prepare_prior(root,output,device='cuda'):
    root,output=Path(root),Path(output)
    output.mkdir(parents=True,exist_ok=True); (output/'cache').mkdir(exist_ok=True)
    source=root/'outputs/dino_xyz_v1'
    records=read_jsonl(source/'manifest.jsonl')
    if {s:sum(r['split']==s for r in records) for s in ('train','val','test')}!=dict(train=1234,val=208,test=582):
        raise RuntimeError('Original sample protocol changed')
    assets=asset_paths(root,['gazelle','dino'])
    metadata=dict(version='gazelle-input-prior-v1',manifest_sha256=file_hash(source/'manifest.jsonl'),
        dino_cache_provenance=json.loads((source/'cache_provenance.json').read_text())['digest'],
        gazelle_sha256=file_hash(assets['gazelle']),dino_sha256=file_hash(assets['dino']),
        code_sha256=file_hash(root/'src/cvgte/xyz_prior_data.py'),
        gazelle_code_sha256=file_hash(root/'src/vendor/gazelle/gazelle/model.py'),
        input_only='Frozen DINO image features, corrected head boxes, input head/view valid; no gaze/eye GT or visibility',
        image_plane='448x448 undistorted original baseline image plane',fields=list(PRIOR_FIELDS))
    digest=hashlib.sha256(json.dumps(metadata,sort_keys=True).encode()).hexdigest()
    if (output/'provenance.json').exists() and json.loads((output/'provenance.json').read_text())['digest']!=digest:
        raise RuntimeError('Prior provenance changed: choose another output')
    atomic_json(output/'provenance.json',dict(metadata,digest=digest))
    gazelle=CachedOriginalGazelle(root,device)
    rows=[]; generated=0; missing=0
    for index,record in enumerate(records):
        inputs=input_cache(record['cache_path'])
        valid=inputs['head_valid'] & inputs['view_valid']
        path=cache_path(output,record['sample_id'])
        if path.exists():
            with np.load(path,allow_pickle=False) as archive:
                if str(archive['provenance_digest'])!=digest or set(archive.files)!=set(PRIOR_FIELDS)|{'provenance_digest'}:
                    raise RuntimeError('Invalid resumed prior cache: '+str(path))
                if not np.array_equal(archive['prior_valid'],valid): raise RuntimeError('Prior input validity changed')
        else:
            values=gazelle.infer(inputs['semantic'],inputs['head_bbox'],valid)
            if not np.isfinite(values['heatmap']).all() or not np.isfinite(values['inout_probability']).all():
                raise RuntimeError('Nonfinite GazeLLE output')
            temporary=path.with_suffix('.npz.part')
            with temporary.open('wb') as handle:
                np.savez_compressed(handle,**values,provenance_digest=np.asarray(digest))
            os.replace(temporary,path); generated+=1
        missing+=int((~valid).sum())
        rows.append(dict(record,prior_cache_path=str(path)))
        if (index+1)%25==0 or index+1==len(records):
            progress=dict(status='running',ready=index+1,total=len(records),generated=generated,missing_head_views=missing)
            atomic_json(output/'progress.json',progress); print(json.dumps(progress),flush=True)
    temporary=output/'manifest.jsonl.part'
    with temporary.open('w') as handle:
        for row in rows: handle.write(json.dumps(row,allow_nan=False)+'\n')
    os.replace(temporary,output/'manifest.jsonl')
    summary=dict(status='complete',ready=len(rows),generated=generated,missing_head_views=missing,
        manifest_path=str(output/'manifest.jsonl'),manifest_sha256=file_hash(output/'manifest.jsonl'),provenance_digest=digest,
        frozen_parameters=all(not p.requires_grad for p in gazelle.model.parameters()))
    atomic_json(output/'summary.json',summary); atomic_json(output/'progress.json',summary)
    return summary


@lru_cache(maxsize=64)
def cached_prior(path):
    with np.load(path,allow_pickle=False) as archive:
        if set(archive.files)!=set(PRIOR_FIELDS)|{'provenance_digest'}: raise ValueError('Unexpected prior cache inputs')
        return {key:archive[key] for key in PRIOR_FIELDS}


class PriorDataset(DirectDataset):
    def batch(self,indices,device):
        inputs,labels,ids=super().batch(indices,device)
        values=[cached_prior(self.records[int(i)]['prior_cache_path']) for i in indices]
        for name,key in [('prior_heatmap','heatmap'),('prior_inout_probability','inout_probability'),('prior_valid','prior_valid')]:
            inputs[name]=torch.from_numpy(np.stack([v[key] for v in values])).to(device)
        return inputs,labels,ids
