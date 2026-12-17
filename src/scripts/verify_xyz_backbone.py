"""Verify reused features against the actual frozen public DINO on server GPU."""
import json
import numpy as np
import torch
from cvgte.xyz_data import FrozenDINO, canonical_inputs, load_images
from cvgte.training import read_jsonl, atomic_json
from cvgte.xyz_experiment import ROOT, OUTPUT

torch.set_num_threads(6)
row=read_jsonl(OUTPUT/'smoke_manifest.jsonl')[0]
inputs=canonical_inputs(row)
network=FrozenDINO(ROOT)
assert not any(p.requires_grad for p in network.parameters())
features=network.infer(load_images(row,inputs))
with np.load(row['cache_path'],allow_pickle=False) as cache:
    existing=cache['semantic']
    maximum=float(np.max(np.abs(features.astype(np.float32)-existing.astype(np.float32))))
    np.testing.assert_allclose(features,existing,rtol=.001,atol=.001)
result=dict(status='complete',actual_dino_parameters_frozen=True,feature_shape=list(features.shape),
            sample_id=row['sample_id'],max_absolute_difference=maximum,
            no_gazelle_gat_depth_or_eye_models_loaded=True)
atomic_json(OUTPUT/'backbone_verification.json',result)
print(json.dumps(result),flush=True)
