"""S1 high-resolution arm. Reuses the locked A3/S-series training/evaluation code."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from . import semantic_study as ss
from .model import self_supervised_loss
from .training import atomic_json, file_hash

ROOT = ss.ROOT
OUT = ROOT / "outputs/s_series_v2"
FEATURES = ROOT / "outputs/encoder_features_v2"
VARIANT = "S1_dino1344"
ss.OUT = OUT
ss.FEAT = FEATURES
ss.VARIANTS[VARIANT] = dict(sem="dino1344", dim=1024)

def provenance(fold):
    return dict(display="S1 (DINOv2 1344x1008)", internal_variant=VARIANT,
        fold=fold, seed=42, feature_directory=str(FEATURES),
        initialization=str(ss.f4.init_path(42)),
        initialization_sha256=file_hash(ss.f4.init_path(42)),
        manifest_sha256=file_hash(ss.ds.fold_dir(fold) / "manifest.jsonl"),
        source_sha256={name: file_hash(ROOT / "src" / name) for name in [
            "cvgte/semantic_study.py", "cvgte/a3_surface_experiment.py",
            "cvgte/model.py", "scripts/extract_dino1344.py", "cvgte/s_series_v2.py"]},
        configuration=ss.ds.configuration(fold),
        inference="float32", cache="float16", width=1344, height=1008,
        candidate_policy="A3 surface_mixed; unchanged",
        new_training="four leave-one-scene-out folds, seed42 only")

def smoke():
    mf = ROOT / "outputs/surface_sampling_gt_pi3x/full/shards/Kitchen/manifest.jsonl"
    first = json.loads(mf.read_text().splitlines()[0])
    rows = [r for r in ss.ds.rows_for("Kitchen") if r["sample_id"] == first["sample_id"]]
    assert len(rows) == 1
    labels = ss.ds.train_labels()
    data = ss.Dataset(rows, labels, 42, ss.VARIANTS[VARIANT])
    base = ss.a3.Dataset(rows, "lookat_psi", labels, 42)
    data.set_epoch(0, False)
    base.set_epoch(0, False)
    inp, gt, _ = data.batch([0], "cuda")
    ref, _, _ = base.batch([0], "cuda")
    assert torch.equal(inp["query_xyz_m"], ref["query_xyz_m"])
    assert inp["semantic"].shape == (1, 6, 1024, 72, 96)
    model, _, _ = ss.build_model(ss.VARIANTS[VARIANT], 42)
    model = model.cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    pred = model(inp)
    loss, stats = self_supervised_loss(pred, gt)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    optimizer.step()
    assert torch.allclose(pred["probabilities"].sum(-1), torch.ones(1, device="cuda"), atol=1e-5)
    atomic_json(OUT / "smoke.json", dict(status="passed", sample_id=rows[0]["sample_id"],
        feature_shape=list(inp["semantic"].shape), loss=float(loss),
        candidate_same_as_A3=True, finite_gradients=True, probability_normalized=True,
        peak_gpu_gib=torch.cuda.max_memory_allocated()/2**30, provenance=provenance("Kitchen")))
    print("SMOKE PASSED", float(loss), flush=True)

def run(fold):
    for scene in ss.FOLDS:
        info = json.loads((FEATURES / f"extract_{scene}.json").read_text())
        if info["status"] != "complete" or info["limited"]:
            raise RuntimeError(f"Incomplete features: {scene}")
    d = ss.run_dir(fold, VARIANT, 42)
    d.mkdir(parents=True, exist_ok=True)
    meta = provenance(fold)
    p = d / "provenance.json"
    if p.exists() and json.loads(p.read_text()) != meta:
        raise RuntimeError("Configuration changed; use a new run directory")
    atomic_json(p, meta)
    ss.train(fold, VARIANT, 42)
    ss.evaluate(fold, VARIANT, 42)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["smoke", "task"])
    p.add_argument("--tasks")
    p.add_argument("--index", type=int)
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.stage == "smoke":
        smoke()
    else:
        fold = Path(a.tasks).read_text().splitlines()[a.index].strip()
        if fold not in ss.FOLDS:
            raise ValueError(fold)
        run(fold)

if __name__ == "__main__":
    main()
