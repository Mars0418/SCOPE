"""Train the official GFIE architecture on the complete official GFIE split.

This produces self-trained weights, not the inaccessible author checkpoint.
Choose initialization explicitly.  imagenet_both is an acknowledged departure
from the author's Gaze360 EGD + ImageNet GGH initialization.
The official dataset and its augmentation functions are executed unchanged.
No test images or test metrics are used here; native_check.py evaluates once
after all 20 training epochs and validation-loss checkpoint selection.
"""
from __future__ import annotations
import argparse
import ast
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import sys
import time
from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms
import torchvision.transforms.functional as TF

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
from experiments.gfie_mvgt_v1 import model_bridge as bridge

DATA_DEFAULT = ROOT / "data/gfie_v1"
IMAGENET_DEFAULT = ROOT / "models/gfie_official_v1/initialization/resnet50-19c8e357.pth"
OUTPUT_DEFAULT = ROOT / "outputs/gfie_mvgt_v1/gfie_pretrain"
PUBLISH_DIR = ROOT / "models/gfie_official_v1/reproduced"
IMAGENET_SHA256 = "19c8e3572231adff6824a2da93fd67b5986919a2e65f8b6007eab4edee220097"
EXPECTED_COUNTS = {"train": 59217, "valid": 6281}

def now():
    return datetime.now(timezone.utc).isoformat()

def write_json(path, data):
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False))
    temp.replace(path)

def atomic_torch_save(value, path):
    temp = path.with_name(path.name + ".tmp")
    torch.save(value, temp)
    temp.replace(path)

def source_function(path, name, scope):
    tree = ast.parse(path.read_text())
    found = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))
             and n.name == name]
    if len(found) != 1:
        raise ValueError(f"Expected one original {name} in {path}")
    exec(compile(ast.Module(body=found, type_ignores=[]), str(path), "exec"), scope)
    return scope[name]

def official_dataset(dsplit, data_root):
    path = bridge.OFFICIAL_DIR / "dataset/gfie.py"
    scope = {"__name__": __name__, "np": np, "pd": pd, "os": os,
             "Image": Image, "torch": torch, "Dataset": Dataset,
             "transforms": transforms, "TF": TF, "img_utils": bridge._img_utils()}
    cls = source_function(path, "GFIEDataset", scope)
    collate = source_function(path, "collate_fn", scope)
    opt = SimpleNamespace(
        DATASET=SimpleNamespace(root_dir=str(data_root), rgb="rgb", depth="depth",
            camerapara="CameraKinect.npy", train="train_annotation.txt",
            valid="valid_annotation.txt", test="test_annotation.txt"),
        TRAIN=SimpleNamespace(input_size=224, output_size=64))
    return cls(dsplit, opt, show=False), collate

def build_initialized_model(initialization, imagenet_path, gaze360_backbone=None):
    """Match official init exactly, except explicitly chosen ImageNet EGD."""
    if str(bridge.OFFICIAL_DIR) not in sys.path:
        sys.path.insert(0, str(bridge.OFFICIAL_DIR))
    from gfiemodel.gfienet import GFIENet
    from gfiemodel.resnet import resnet50
    if bridge.sha256(imagenet_path) != IMAGENET_SHA256:
        raise ValueError("ImageNet checkpoint is not the pinned official resnet50-19c8e357 file")
    original_resnet = resnet50(pretrained=False)
    # This exact hash-pinned official 2017 PyTorch checkpoint uses legacy tar
    # serialization, unsupported by weights_only=True. No other file is allowed.
    image_state = torch.load(imagenet_path, map_location="cpu", weights_only=False)
    original_resnet.load_state_dict(image_state, strict=True)
    model = GFIENet(pretrained=False)
    # Official Encoder replaces the ImageNet 3-channel conv1 with a new 6-channel
    # conv1. Keep that freshly initialized layer; copy all other encoder layers.
    enc_state = {k: v for k, v in original_resnet.state_dict().items()
                 if k != "conv1.weight" and not k.startswith("fc.")}
    result = model.ggh_module.encoder.load_state_dict(enc_state, strict=False)
    if set(result.missing_keys) != {"conv1.weight"} or result.unexpected_keys:
        raise RuntimeError(f"Unexpected GGH ImageNet mapping: {result}")
    if initialization == "official_gaze360":
        if gaze360_backbone is None or not Path(gaze360_backbone).is_file():
            raise FileNotFoundError("The author Gaze360-pretrained ResNet50 backbone is required for official_gaze360")
        state = torch.load(gaze360_backbone, map_location="cpu", weights_only=True)
        model.egd_module.backbone.load_state_dict(state, strict=True)
        direction_init = {"kind": "author_Gaze360_ResNet50_backbone",
                          "path": str(gaze360_backbone),
                          "sha256": bridge.sha256(gaze360_backbone)}
        difference = None
    elif initialization == "imagenet_both":
        body = nn.Sequential(*list(original_resnet.children())[:-1])
        model.egd_module.backbone.load_state_dict(body.state_dict(), strict=True)
        direction_init = {"kind": "ImageNet_ResNet50", "path": str(imagenet_path),
                          "sha256": IMAGENET_SHA256}
        difference = "EGD backbone uses ImageNet instead of the inaccessible author Gaze360-pretrained ResNet50. This is not a strict reproduction of author initialization."
    else:
        raise ValueError(f"Unknown explicit initialization: {initialization}")
    init_scope = {"nn": nn, "torch": torch}
    weights_init = source_function(bridge.OFFICIAL_DIR / "utils/model_utils.py",
                                   "weights_init", init_scope)
    model.egd_module.fc.apply(weights_init)
    model.psfov_module.apply(weights_init)
    model.ggh_module.decoder.apply(weights_init)
    provenance = {
        "weight_origin": "self-trained official GFIE architecture",
        "not_author_published_checkpoint": True,
        "initialization_mode": initialization,
        "direction_backbone_initialization": direction_init,
        "heatmap_encoder_initialization": {
            "kind": "ImageNet_ResNet50_except_new_6channel_conv1",
            "path": str(imagenet_path), "sha256": IMAGENET_SHA256},
        "initialization_difference_from_author": difference,
        "official_head_initialization": "EGD fc, PSFoV, GGH decoder apply original weights_init",
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad)}
    return model, provenance

def original_loss(outputs, target_heatmap, target_direction):
    """Official reductions and native target dtype, preserving batch dimension."""
    heat = outputs["pred_heatmap"][:, 0]
    direction = outputs["pred_gazevector"]
    mse = nn.functional.mse_loss(heat, target_heatmap, reduction="none")
    mse = mse.mean(dim=1).mean(dim=1).sum() / heat.shape[0]
    cos = (1 - nn.functional.cosine_similarity(direction, target_direction,
                                               dim=1, eps=1e-8)).sum() / heat.shape[0]
    return {"loss": 10000 * mse + 10 * cos, "heatmap_mse": mse,
            "direction_cosine": cos}

def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

def random_state(generator):
    ns = np.random.get_state()
    return {
        "python": random.getstate(), "numpy_type": ns[0],
        "numpy_state": torch.from_numpy(ns[1].astype(np.int64)),
        "numpy_pos": int(ns[2]), "numpy_has_gauss": int(ns[3]),
        "numpy_cached_gaussian": float(ns[4]),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "loader_generator": generator.get_state()}

def restore_random_state(state, generator):
    random.setstate(state["python"])
    np.random.set_state((state["numpy_type"], state["numpy_state"].numpy().astype(np.uint32),
                        state["numpy_pos"], state["numpy_has_gauss"],
                        state["numpy_cached_gaussian"]))
    torch.set_rng_state(state["torch"])
    if state["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])
    generator.set_state(state["loader_generator"])

def dataset_provenance(data_root, require_audit=True):
    out = {}
    scene_sets = {}
    for split, expected in EXPECTED_COUNTS.items():
        p = data_root / f"{split}_annotation.txt"
        with p.open(newline="") as f:
            rows = list(csv.DictReader(f))
        if len(rows) != expected:
            raise ValueError(f"{split} requires {expected} complete official rows; got {len(rows)}")
        keys = {(int(float(r["scene_id"])), int(float(r["frame_id"]))) for r in rows}
        if len(keys) != len(rows):
            raise ValueError(f"Duplicate sample key in {split}")
        scene_sets[split] = {k[0] for k in keys}
        out[split] = {"count": len(rows), "annotation_sha256": bridge.sha256(p),
                      "scene_ids": sorted(scene_sets[split])}
    if scene_sets["train"] & scene_sets["valid"]:
        raise ValueError("Official train/validation scene overlap")
    out["camera_sha256"] = bridge.sha256(data_root / "CameraKinect.npy")
    audit = ROOT / "outputs/gfie_mvgt_v1/data_gfie_official_audit.json"
    if require_audit and not audit.is_file():
        raise FileNotFoundError("Full official GFIE data audit is required before formal training")
    if audit.is_file():
        checked = json.loads(audit.read_text())
        if checked.get("status") != "passed" or Path(checked["dataset"]).resolve() != data_root:
            raise RuntimeError("Independent GFIE data audit did not pass for this data root")
        for split in EXPECTED_COUNTS:
            details = checked["splits"][split]
            if details["annotation_sha256"] != out[split]["annotation_sha256"]:
                raise RuntimeError(f"Audited {split} annotation hash differs from current file")
            if details["rows"] != EXPECTED_COUNTS[split]:
                raise RuntimeError(f"Audited {split} count differs from official full split")
        out["independent_data_audit_path"] = str(audit)
        out["independent_data_audit_sha256"] = bridge.sha256(audit)
    return out

def epoch_pass(model, loader, optimizer, device, training, progress):
    model.train(training)
    sums = {"loss": 0.0, "heatmap_mse": 0.0, "direction_cosine": 0.0}
    count = 0
    start = time.monotonic()
    with torch.set_grad_enabled(training):
        for step, data in enumerate(loader):
            inputs = [data[k].to(device, non_blocking=True)
                      for k in ("simg", "himg", "headloc", "matrixT")]
            labels = [data[k].to(device, non_blocking=True)
                      for k in ("gaze_heatmap", "gaze_vector")]
            if training:
                optimizer.zero_grad(set_to_none=True)
            outputs = model(*inputs)
            terms = original_loss(outputs, *labels)
            if not torch.isfinite(terms["loss"]):
                raise FloatingPointError(f"Nonfinite {'train' if training else 'validation'} loss at batch {step}")
            if training:
                terms["loss"].backward()
                gradients_finite = torch.stack([
                    torch.isfinite(p.grad).all() for p in model.parameters()
                    if p.grad is not None]).all()
                if not bool(gradients_finite):
                    raise FloatingPointError(f"Nonfinite gradient at batch {step}")
                optimizer.step()
            bs = inputs[0].shape[0]
            for k in sums:
                sums[k] += float(terms[k].detach().cpu()) * bs
            count += bs
            if step % 50 == 0 or step + 1 == len(loader):
                elapsed = time.monotonic() - start
                payload = {"phase": "train" if training else "validation",
                           "step": step + 1, "steps": len(loader),
                           "samples": count, "seconds": elapsed,
                           **{k: v / count for k, v in sums.items()}}
                progress(payload)
    return {**{k: v / count for k, v in sums.items()}, "samples": count,
            "seconds": time.monotonic() - start}

def run(args):
    if args.initialization == "official_gaze360" and args.gaze360_backbone is None:
        raise ValueError("--gaze360-backbone is required for official_gaze360")
    data_root = Path(args.data_root).resolve()
    imagenet = Path(args.imagenet).resolve()
    output = Path(args.output or (str(OUTPUT_DEFAULT) + ("_smoke" if args.smoke else ""))).resolve()
    output.relative_to(ROOT)
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / ".training.lock").open("a+")
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError(f"Another pretraining process owns {output}")
    status = {"status": "starting", "started_utc": now(), "output": str(output),
              "smoke_only": bool(args.smoke), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
              "weight_origin": "self-trained official GFIE architecture"}
    try:
        previous = json.loads((output / "run.json").read_text()) if (output / "run.json").is_file() else {}
        write_json(output / "run.json", status)
        torch.set_num_threads(args.cpu_threads)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
        datasets = dataset_provenance(data_root, require_audit=not args.smoke)
        model, init_info = build_initialized_model(
            args.initialization, imagenet, args.gaze360_backbone)
        model.to(args.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)
        ds_train, collate = official_dataset("train", data_root)
        ds_valid, _ = official_dataset("valid", data_root)
        if (len(ds_train), len(ds_valid)) != (59217, 6281):
            raise ValueError("Official datasets do not have complete train/valid sizes")
        epochs = 1 if args.smoke else 20
        bs = 2 if args.smoke else args.batch_size
        if not args.smoke and bs != 32:
            raise ValueError("Formal official-protocol training requires batch size 32")
        if args.smoke:
            ds_train = Subset(ds_train, range(4))
            ds_valid = Subset(ds_valid, range(4))
        gen = torch.Generator().manual_seed(args.seed)
        train_loader = DataLoader(ds_train, batch_size=bs, shuffle=True,
            num_workers=args.workers, collate_fn=collate, worker_init_fn=seed_worker,
            generator=gen, pin_memory=args.device.startswith("cuda"), drop_last=False)
        valid_loader = DataLoader(ds_valid, batch_size=bs, shuffle=False,
            num_workers=args.workers, collate_fn=collate, worker_init_fn=seed_worker,
            generator=gen, pin_memory=args.device.startswith("cuda"), drop_last=False)
        sources = [Path(__file__), Path(bridge.__file__), bridge.OFFICIAL_DIR / "dataset/gfie.py",
                   bridge.OFFICIAL_DIR / "utils/img_utils.py",
                   bridge.OFFICIAL_DIR / "utils/model_utils.py"]
        sources += sorted((bridge.OFFICIAL_DIR / "gfiemodel").glob("*.py"))
        config = {"official_commit": bridge.OFFICIAL_COMMIT,
            "source_sha256": {str(p.relative_to(ROOT)): bridge.sha256(p) for p in sources},
            "initialization": init_info, "data": datasets, "data_root": str(data_root),
            "seed": args.seed, "epochs": epochs, "batch_size": bs,
            "lr": 1e-4, "weight_decay": 1e-4, "optimizer": "Adam",
            "scheduler": None, "frozen_parameters": [],
            "loss": "10000 * mean heatmap MSE + 10 * mean(1-cosine direction)",
            "augmentation": "unmodified official GFIEDataset train augmentation: fixed bbox expansion, optional bbox jitter, crop, horizontal flip and photometric",
            "eye_condition": "annotated native GFIE eye coordinates as input",
            "selection": "minimum full validation mean original total loss across completed epochs",
            "test_usage": "none; final native_check.py once after publication",
            "departure_from_official_selection": "select by validation total loss, no per-epoch test evaluation and no original inverted cosine checkpoint condition",
            "seed_before_initialization": True, "smoke_only": bool(args.smoke),
            "precision": "float32 model; native float64 direction labels",
            "loader_workers": args.workers}
        fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
        config["config_sha256"] = fingerprint
        if (output / "config.json").is_file():
            old_config = json.loads((output / "config.json").read_text())
            if old_config["config_sha256"] != fingerprint:
                raise RuntimeError("Existing output protocol/config differs; use a new output directory")
        else:
            write_json(output / "config.json", config)
        if previous.get("status") == "complete":
            valid_completion = bool(args.smoke)
            marker_path = PUBLISH_DIR / "completed.json"
            if not args.smoke and marker_path.is_file():
                marker = json.loads(marker_path.read_text())
                final_path = Path(marker["checkpoint"])
                provenance_path = PUBLISH_DIR / "model_provenance.json"
                if marker.get("config_sha256") != fingerprint:
                    raise RuntimeError("Published completion marker protocol hash mismatch")
                if final_path.is_file() and provenance_path.is_file():
                    if bridge.sha256(final_path) != marker["checkpoint_sha256"]:
                        raise RuntimeError("Published checkpoint hash changed; refusing to claim completion")
                    if bridge.sha256(provenance_path) != marker["model_provenance_sha256"]:
                        raise RuntimeError("Published model provenance hash changed")
                    valid_completion = True
            if valid_completion:
                write_json(output / "run.json", previous)
                print(json.dumps({"status": "already_complete_verified", "run": previous}), flush=True)
                return previous
            # An interrupted publication can be recovered from last/best after
            # their protocol hashes and saved epoch counts are checked below.
        history = []
        start_epoch, best_loss = 0, float("inf")
        if (output / "last.pt").is_file():
            last = torch.load(output / "last.pt", map_location="cpu", weights_only=True)
            if last["config_sha256"] != fingerprint:
                raise RuntimeError("Resume checkpoint protocol hash mismatch")
            model.load_state_dict(last["state_dict"], strict=True)
            optimizer.load_state_dict(last["optimizer"])
            restore_random_state(last["rng"], gen)
            start_epoch = int(last["epoch"])
            best_loss = float(last["best_val_loss"])
            history = list(last["history"])
            write_json(output / "history.json", history)
        for epoch0 in range(start_epoch, epochs):
            epoch_start = time.monotonic()
            def progress(payload):
                status.update(status="running", epoch=epoch0 + 1,
                              total_epochs=epochs, progress=payload, updated_utc=now())
                write_json(output / "run.json", status)
                print(json.dumps({"epoch": epoch0 + 1, **payload}), flush=True)
            train_stats = epoch_pass(model, train_loader, optimizer, args.device, True, progress)
            val_stats = epoch_pass(model, valid_loader, optimizer, args.device, False, progress)
            if train_stats["samples"] != len(ds_train) or val_stats["samples"] != len(ds_valid):
                raise RuntimeError("Incomplete epoch: refuse checkpoint selection/publication")
            row = {"epoch": epoch0 + 1, "train": train_stats, "validation": val_stats,
                   "epoch_seconds": time.monotonic() - epoch_start, "completed_utc": now()}
            improved = val_stats["loss"] < best_loss
            if improved:
                best_loss = val_stats["loss"]
            row["new_best_val_loss"] = improved
            history.append(row)
            state = {"epoch": epoch0 + 1, "state_dict": model.state_dict(),
                "optimizer": optimizer.state_dict(), "best_val_loss": best_loss,
                "config_sha256": fingerprint, "rng": random_state(gen),
                "history": history, "weight_origin": "self-trained official GFIE architecture",
                "initialization_mode": args.initialization}
            if improved:
                atomic_torch_save(state, output / "best_val_loss.pt")
            atomic_torch_save(state, output / "last.pt")
            write_json(output / "history.json", history)
        best = torch.load(output / "best_val_loss.pt", map_location="cpu", weights_only=True)
        if best["config_sha256"] != fingerprint or len(history) != epochs:
            raise RuntimeError("Cannot publish an incomplete/mismatched training protocol")
        if [row["epoch"] for row in history] != list(range(1, epochs + 1)):
            raise RuntimeError("Cannot publish training with missing/duplicate epochs")
        if any(row["train"]["samples"] != len(ds_train) or row["validation"]["samples"] != len(ds_valid) for row in history):
            raise RuntimeError("Cannot publish training with incomplete sample counts")
        status.update(status="complete", completed_utc=now(), completed_epochs=epochs,
                      best_epoch=int(best["epoch"]), best_val_loss=float(best["best_val_loss"]),
                      config_sha256=fingerprint)
        if not args.smoke:
            PUBLISH_DIR.mkdir(parents=True, exist_ok=True)
            final = PUBLISH_DIR / "gfiemodel.pt.tar"
            if (PUBLISH_DIR / "completed.json").exists():
                existing = json.loads((PUBLISH_DIR / "completed.json").read_text())
                if existing.get("config_sha256") != fingerprint:
                    raise RuntimeError("Preserving an existing published model from a different protocol")
            # Publish only selected weights/metadata; optimizer and RNG stay in
            # the full resume checkpoint under the training output directory.
            published = {"epoch": int(best["epoch"]), "state_dict": best["state_dict"],
                         "best_val_loss": float(best["best_val_loss"]),
                         "config_sha256": fingerprint,
                         "weight_origin": "self-trained official GFIE architecture",
                         "initialization_mode": args.initialization}
            atomic_torch_save(published, final)
            final_sha = bridge.sha256(final)
            model_provenance = {**config, "completed_utc": now(),
                "best_epoch": int(best["epoch"]), "best_val_loss": float(best["best_val_loss"]),
                "checkpoint_path": str(final), "checkpoint_sha256": final_sha,
                "training_output": str(output), "completed_epochs": epochs,
                "native_test_status": "not_yet_evaluated",
                "author_checkpoint_downloaded": False}
            write_json(PUBLISH_DIR / "model_provenance.json", model_provenance)
            marker = {"status": "complete", "completed_utc": now(),
                "config_sha256": fingerprint, "checkpoint": str(final),
                "checkpoint_sha256": final_sha,
                "model_provenance_sha256": bridge.sha256(PUBLISH_DIR / "model_provenance.json"),
                "best_epoch": int(best["epoch"]), "completed_epochs": epochs,
                "training_output": str(output), "initialization_mode": args.initialization,
                "weight_origin": "self-trained official GFIE architecture"}
            write_json(PUBLISH_DIR / "completed.json", marker)
            status.update(published_checkpoint=str(final), published_checkpoint_sha256=final_sha,
                          completion_marker=str(PUBLISH_DIR / "completed.json"))
        else:
            status["formal_checkpoint_published"] = False
        write_json(output / "run.json", status)
        print(json.dumps(status, ensure_ascii=False, indent=2), flush=True)
        return status
    except BaseException as e:
        status.update(status="interrupted" if isinstance(e, KeyboardInterrupt) else "failed",
                      error_type=type(e).__name__, error=str(e), failed_utc=now())
        write_json(output / "run.json", status)
        raise
    finally:
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
        lock.close()

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--cpu-threads", type=int, default=4)
    p.add_argument("--seed", type=int, default=235)
    p.add_argument("--initialization", choices=["imagenet_both", "official_gaze360"], required=True,
                   help="Choose explicitly; imagenet_both is not strict author initialization")
    p.add_argument("--gaze360-backbone")
    p.add_argument("--imagenet", default=str(IMAGENET_DEFAULT))
    p.add_argument("--data-root", default=str(DATA_DEFAULT))
    p.add_argument("--output")
    p.add_argument("--smoke", action="store_true",
                   help="4 train + 4 validation rows, one epoch, batch2; never publishes model")
    args = p.parse_args()
    run(args)

if __name__ == "__main__":
    main()
