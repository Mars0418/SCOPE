"""Frozen SigLIP2 at the user-selected 448x448; separate caches, no gaze labels."""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
import cv2
import numpy as np
import torch
from transformers import AutoModel

ROOT=Path("/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project")
sys.path.insert(0,str(ROOT/"src"))
sys.path.insert(0,str(ROOT/"src/scripts"))
from extract_encoder_features import scaled_undistort, norm
from cvgte.training import atomic_json
OUT=ROOT/"outputs/encoder_features_siglip448_v1/siglip448"
CONFIG=dict(model="siglip2-so400m-patch16-512",input_hw=[448,448],
    grid_hw=[28,28],feature_dim=1152,mean=[.5]*3,std=[.5]*3,
    inference_dtype="float32",cache_dtype="float16",interpolate_pos_encoding=True,
    resize="area then undistort with scaled K",view_batch=1,
    distortion_note="4:3 resized to square by user decision; not aspect preserving")

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument("scene",choices=["Commons","Kitchen","Lab","Shop"])
    p.add_argument("--limit",type=int,default=0)
    a=p.parse_args()
    model_dir=ROOT/"models/siglip2-so400m-patch16-512"
    config=dict(CONFIG,model_config_sha256=hashlib.sha256((model_dir/"config.json").read_bytes()).hexdigest())
    signature=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    model=AutoModel.from_pretrained(model_dir,torch_dtype=torch.float32,
        local_files_only=True).vision_model.eval().cuda()
    manifest=ROOT/f"outputs/surface_sampling_gt_pi3x/full/shards/{a.scene}/manifest.jsonl"
    rows=[json.loads(l) for l in manifest.read_text().splitlines()]
    if a.limit:rows=rows[:a.limit]
    OUT.mkdir(parents=True,exist_ok=True)
    start=time.time();done=0
    for r in rows:
        sid=r["sample_id"];dest=OUT/(sid.replace("/","__")+".npz")
        if dest.exists():
            with np.load(dest) as old:
                assert str(old["config_signature"])==signature
                assert old["semantic"].shape==(6,1152,28,28)
            done+=1;continue
        features=[]
        for v in r["views"]:
            raw=cv2.imread(v["image"],cv2.IMREAD_COLOR)
            if raw is None:raise FileNotFoundError(v["image"])
            image=scaled_undistort(cv2.cvtColor(raw,cv2.COLOR_BGR2RGB),v,448,448)
            x=norm(image,[.5]*3,[.5]*3)
            f=model(pixel_values=x,interpolate_pos_encoding=True).last_hidden_state
            assert f.shape==(1,784,1152),f.shape
            assert torch.isfinite(f).all()
            features.append(f.reshape(28,28,1152).permute(2,0,1).half().cpu().numpy())
        tmp=dest.with_suffix(".npz.tmp")
        with open(tmp,"wb") as out:
            np.savez(out,semantic=np.stack(features),sample_id=sid,config_signature=signature)
        tmp.replace(dest);done+=1
        if done%50==0 or done==1:print(a.scene,done,len(rows),flush=True)
    atomic_json(OUT.parent/f"extract_{a.scene}.json",dict(status="smoke_complete" if a.limit else "complete",
        done=done,total=len(rows),limited=bool(a.limit),configuration=config,
        signature=signature,seconds=time.time()-start))
    print("COMPLETE",a.scene,done,flush=True)

if __name__=="__main__":
    main()
