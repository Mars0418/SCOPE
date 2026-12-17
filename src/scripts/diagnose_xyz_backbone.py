"""Diagnose preprocessing roundoff without modifying locked training caches."""
import json
import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from cvgte.xyz_data import FrozenDINO, canonical_inputs, load_images
from cvgte.preprocess import canonical_camera
from cvgte.training import read_jsonl, atomic_json
from cvgte.xyz_experiment import ROOT, OUTPUT

torch.set_num_threads(6)
row=read_jsonl(OUTPUT/'smoke_manifest.jsonl')[0]
network=FrozenDINO(ROOT)
assert not any(p.requires_grad for p in network.parameters())
with np.load(row['cache_path'],allow_pickle=False) as cache:
    existing=cache['semantic'].astype(np.float32)
images32=load_images(row,canonical_inputs(row))
images64=[]
for view in row['views']:
    image=cv2.cvtColor(cv2.imread(view['image']),cv2.COLOR_BGR2RGB)
    image=cv2.resize(image,(448,448),interpolation=cv2.INTER_AREA)
    K=canonical_camera(view,448)
    dist=np.asarray(view.get('distortion') or np.zeros(5),np.float64)
    images64.append(cv2.undistort(image,K,dist,None,K))
normalizer=transforms.Compose([transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225]),transforms.Resize((448,448))])
with torch.inference_mode():
    tensor=torch.stack([normalizer(Image.fromarray(im)) for im in images64]).cuda()
    features=network.model.forward_features(tensor)['x_norm_patchtokens'].reshape(6,32,32,1024).permute(0,3,1,2).half().cpu().numpy().astype(np.float32)
diagnostics={}
for name,value in [('float32_K_gpu_normalize',network.infer(images32)),('float64_K_gpu_normalize',network.infer(images64)),('legacy_float64_K_cpu_normalize',features)]:
    difference=np.abs(np.asarray(value,np.float32)-existing)
    diagnostics[name]=dict(max_absolute=float(difference.max()),mean_absolute=float(difference.mean()),
        within_tolerance=bool(np.allclose(value,existing,rtol=.001,atol=.001)))
result=dict(status='complete' if diagnostics['legacy_float64_K_cpu_normalize']['within_tolerance'] else 'mismatch',
    actual_dino_parameters_frozen=True,sample_id=row['sample_id'],feature_shape=list(features.shape),
    diagnostics=diagnostics,no_gazelle_gat_depth_or_eye_models_loaded=True,
    note='Original cache preprocessing retained; no training input has been modified.')
atomic_json(OUTPUT/'backbone_verification.json',result)
print(json.dumps(result),flush=True)
assert result['status']=='complete','Exact legacy preprocessing does not reproduce cache'
