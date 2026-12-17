"""Verify frozen DINO reuse with the exact preprocessing math mode used in v2."""
import json
import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from cvgte.xyz_data import FrozenDINO
from cvgte.preprocess import canonical_camera
from cvgte.training import read_jsonl,atomic_json
from cvgte.xyz_experiment import ROOT,OUTPUT

torch.set_num_threads(6)
row=read_jsonl(OUTPUT/'smoke_manifest.jsonl')[0]
network=FrozenDINO(ROOT)
assert not any(p.requires_grad for p in network.parameters())
images=[]
for view in row['views']:
    image=cv2.cvtColor(cv2.imread(view['image']),cv2.COLOR_BGR2RGB)
    image=cv2.resize(image,(448,448),interpolation=cv2.INTER_AREA)
    K=canonical_camera(view,448)
    images.append(Image.fromarray(cv2.undistort(image,K,np.asarray(view.get('distortion') or np.zeros(5),np.float64),None,K)))
normalizer=transforms.Compose([transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225]),transforms.Resize((448,448))])
with np.load(row['cache_path'],allow_pickle=False) as cache:
    existing=cache['semantic'].astype(np.float32)
diagnostics={}
tensor=torch.stack([normalizer(image) for image in images]).cuda()
for mode in (False,True):
    # V2 MapAnything import globally enables TF32; this duplicates only the math flag,
    # not the geometry model. No gaze/eye/depth input is used.
    torch.backends.cuda.matmul.allow_tf32=mode
    with torch.inference_mode():
        features=network.model.forward_features(tensor)['x_norm_patchtokens'].reshape(6,32,32,1024).permute(0,3,1,2).half().cpu().numpy().astype(np.float32)
    difference=np.abs(features-existing)
    diagnostics[str(mode)]=dict(max_absolute=float(difference.max()),mean_absolute=float(difference.mean()),
                               matched=bool(np.allclose(features,existing,rtol=.001,atol=.001)))
result=dict(status='complete' if diagnostics['True']['matched'] else 'mismatch',
    actual_dino_parameters_frozen=True,sample_id=row['sample_id'],feature_shape=list(existing.shape),
    tf32_comparison=diagnostics,expected_v2_tf32=True,
    source_evidence='vendor/map-anything/mapanything/models/mapanything/model.py:89 globally enables TF32',
    no_gazelle_gat_depth_or_eye_models_loaded=True,
    note='Historical frozen feature cache unchanged; matching compute precision does not supply geometric information.')
atomic_json(OUTPUT/'backbone_verification.json',result)
print(json.dumps(result),flush=True)
assert result['status']=='complete','TF32-only DINO verification mismatch'
