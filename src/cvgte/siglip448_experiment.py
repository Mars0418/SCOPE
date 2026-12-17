"""Future user-selected A3 baseline: frozen SigLIP2 448x448, GT2D.
Historical S2 remains SigLIP2 512x384. No automatic training on import or smoke.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from . import semantic_study as ss
from .model import self_supervised_loss
from .training import atomic_json

ROOT=ss.ROOT
ss.OUT=ROOT/"outputs/siglip448_v1"
ss.FEAT=ROOT/"outputs/encoder_features_siglip448_v1"
NAME="siglip448"
SPEC=dict(sem="siglip448",dim=1152)
ss.VARIANTS[NAME]=SPEC

def smoke():
    row=json.loads((ROOT/"outputs/surface_sampling_gt_pi3x/full/shards/Kitchen/manifest.jsonl").read_text().splitlines()[0])
    ds=ss.Dataset([row],ss.ds.train_labels(),42,SPEC)
    inp,gt,_=ds.batch([0],"cuda")
    model,_,_=ss.build_model(SPEC,42)
    model=model.cuda()
    pred=model(inp)
    loss,stats=self_supervised_loss(pred,gt)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    assert inp["semantic"].shape==(1,6,1152,28,28)
    assert torch.allclose(pred["probabilities"].sum(-1),torch.ones(1,device="cuda"),atol=1e-5)
    atomic_json(ss.OUT/"smoke.json",dict(status="passed",feature_shape=list(inp["semantic"].shape),
        forward_backward=True,loss=float(loss.detach()),trained=False,
        note="Random fresh 1152-d decoder smoke; no performance claim"))
    print("SMOKE PASSED",flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["smoke","train","evaluate"])
    p.add_argument("--fold",choices=ss.FOLDS)
    a=p.parse_args()
    ss.OUT.mkdir(parents=True,exist_ok=True)
    if a.stage=="smoke":smoke();return
    if a.fold is None:raise ValueError("--fold required")
    for scene in ss.FOLDS:
        c=json.loads((ss.FEAT/f"extract_{scene}.json").read_text())
        assert c["status"]=="complete" and not c["limited"],scene
    if a.stage=="train":ss.train(a.fold,NAME,42)
    else:ss.evaluate(a.fold,NAME,42)

if __name__=="__main__":
    main()
