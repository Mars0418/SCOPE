#!/usr/bin/env python
"""Merge completed, equally-versioned scene shards without rereading targets."""
import argparse
import json
import os
from pathlib import Path
from cvgte.preprocess import read_jsonl, write_json_atomic

p=argparse.ArgumentParser()
p.add_argument('--root',required=True)
a=p.parse_args(); root=Path(a.root)
inputs=read_jsonl(root/'inputs.jsonl')
scenes=sorted({r['scene'] for r in inputs})
records=[]; failures=[]; hashes=set()
for scene in scenes:
    shard=root/'shards'/scene
    progress=json.loads((shard/'progress.json').read_text())
    provenance=json.loads((shard/'provenance.json').read_text())
    hashes.add(provenance['provenance_sha256'])
    ready=read_jsonl(shard/'manifest.jsonl')
    failed=read_jsonl(shard/'failures.jsonl')
    expected=sum(r['scene']==scene for r in inputs)
    if len(ready)+len(failed)!=expected: raise ValueError(f'Shard incomplete: {scene} {len(ready)}+{len(failed)} != {expected}')
    records.extend(ready); failures.extend(failed)
if len(hashes)!=1: raise ValueError('Scene shards have different source/config/model versions')
ids=[r['sample_id'] for r in records+failures]
if len(ids)!=len(set(ids)) or set(ids)!={r['sample_id'] for r in inputs}:
    raise ValueError('Shard sample identity coverage mismatch')
records.sort(key=lambda r:r['sample_id']); failures.sort(key=lambda r:r['sample_id'])
for name,values in [('manifest.jsonl',records),('failures.jsonl',failures)]:
    target=root/name; temporary=root/(name+'.merge.tmp')
    with temporary.open('w') as handle:
        for row in values: handle.write(json.dumps(row)+'\n')
    os.replace(temporary,target)
summary={'ready':len(records),'failed':len(failures),'input_samples':len(inputs),
         'complete':True,'provenance_sha256':next(iter(hashes)),
         'coordinate_unit':records[0]['coordinate_unit'] if records else 'raw_calibration_unit',
         'split_ready':{s:sum(r['split']==s for r in records) for s in ['train','val','test']},
         'scene_ready':{s:sum(r['scene']==s for r in records) for s in scenes}}
write_json_atomic(root/'progress.json',summary)
print(json.dumps(summary),flush=True)
