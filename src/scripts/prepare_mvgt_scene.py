#!/usr/bin/env python
"""Independent scene shard; shared config/code hash, no label-dependent filtering."""
import argparse
import json
from pathlib import Path
from cvgte.preprocess import process, read_jsonl

p=argparse.ArgumentParser()
p.add_argument('--config',required=True)
p.add_argument('--input-file',required=True)
p.add_argument('--output',required=True)
p.add_argument('--scene',required=True)
a=p.parse_args()
cfg=json.loads(Path(a.config).read_text())
rows=[r for r in read_jsonl(a.input_file) if r['scene'].lower()==a.scene.lower()]
if not rows: raise ValueError(f'No inputs for requested scene {a.scene}')
print(json.dumps({'scene':a.scene,'input_samples':len(rows)}),flush=True)
print(json.dumps(process(rows,a.output,cfg['project_root'],cfg)),flush=True)
