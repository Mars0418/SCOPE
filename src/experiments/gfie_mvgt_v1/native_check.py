"""Native GFIE full-test checkpoint verification, separate from MVGT.

Uses the pinned official GFIETestDataset and official native decoder verbatim.
The official GFIE benchmark uses annotated eyes as INPUT.  MVGT experiments use
estimated eyes; these conditions must not be merged or labelled as equivalent.
No checkpoint means a hard failure; no random/backbone substitute is allowed.
"""
from __future__ import annotations
import argparse
import ast
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from datetime import datetime, timezone

import numpy as np
import torch
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision.transforms import transforms

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
from experiments.gfie_mvgt_v1 import model_bridge as bridge

EXPECTED_TEST_COUNT = 6281
CONDITION = "native GFIE RGB-D benchmark: annotated eye supplied to official model input and native 3D decoder; distinct from MVGT estimated-eye condition"

def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, np.generic):
        return _jsonable(x.item())
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x

def _write_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(_jsonable(value), ensure_ascii=False, indent=2,
                              allow_nan=False))
    tmp.replace(path)

def _official_functions():
    """Compile only original class/functions, avoiding global utils collisions."""
    path = bridge.OFFICIAL_DIR / "utils/infer_engine.py"
    tree = ast.parse(path.read_text())
    names = {"GFIETestDataset", "collate_fn"}
    selected = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))
                and n.name in names]
    if len(selected) != 2:
        raise RuntimeError("Pinned official dataset/collate definitions not found")
    scope = {"__name__": __name__, "np": np, "pd": pd, "torch": torch,
             "Image": Image, "Dataset": Dataset, "transforms": transforms,
             "os": os, "img_utils": bridge._img_utils()}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"), scope)
    return scope["GFIETestDataset"], scope["collate_fn"]

def _official_auc():
    from sklearn.metrics import roc_auc_score
    path = bridge.OFFICIAL_DIR / "utils/utils.py"
    tree = ast.parse(path.read_text())
    selected = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                and n.name in {"auc", "multi_hot_targets"}]
    scope = {"np": np, "Image": Image, "roc_auc_score": roc_auc_score}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"), scope)
    return scope["auc"]

def make_dataset(data_root):
    cls, collate = _official_functions()
    opt = SimpleNamespace(
        DATASET=SimpleNamespace(root_dir=str(data_root), rgb="rgb", depth="depth",
                                camerapara="CameraKinect.npy", test="test_annotation.txt"),
        TRAIN=SimpleNamespace(input_size=224, output_size=64))
    return cls(opt), collate

def _verify_manifest(data_root):
    """No stride filtering and no input-error filtering. Missing files fail."""
    anno = data_root / "test_annotation.txt"
    with anno.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != EXPECTED_TEST_COUNT:
        raise ValueError(f"Official GFIE test must have {EXPECTED_TEST_COUNT} rows; got {len(rows)}")
    keys = [(int(float(r["scene_id"])), int(float(r["frame_id"]))) for r in rows]
    if len(set(keys)) != len(keys):
        raise ValueError("Official test scene/frame keys are duplicated")
    manifest_digest = hashlib.sha256()
    missing = []
    total_bytes = 0
    for sid, frame in keys:
        for kind, ext in (("rgb", "jpg"), ("depth", "npy")):
            p = data_root / kind / "test" / f"scene{sid}" / f"{frame:04d}.{ext}"
            if not p.is_file():
                missing.append(str(p))
                continue
            s = p.stat()
            total_bytes += s.st_size
            manifest_digest.update(f"{p.relative_to(data_root)}\t{s.st_size}\t{s.st_mtime_ns}\n".encode())
    if missing:
        raise FileNotFoundError(f"Official test has {len(missing)} missing files: {missing[:5]}")
    return rows, {
        "annotation_sha256": bridge.sha256(anno),
        "camera_sha256": bridge.sha256(data_root / "CameraKinect.npy"),
        "file_stat_manifest_sha256": manifest_digest.hexdigest(),
        "file_stat_manifest_scope": "relative path, byte size and mtime_ns for every official test RGB/depth file; not a content hash of image/depth bytes",
        "image_depth_files": 2 * len(rows), "total_image_depth_bytes": total_bytes}

def _summary(values):
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    return {"mean": float(finite.mean()) if len(finite) else None,
            "median": float(np.median(finite)) if len(finite) else None,
            "p90": float(np.quantile(finite, .9)) if len(finite) else None,
            "finite_count": len(finite), "nonfinite_count": len(values) - len(finite)}

def run(args):
    data_root = Path(args.data_root).resolve()
    checkpoint = Path(args.checkpoint).resolve()
    output = Path(args.output).resolve()
    output.relative_to(ROOT)
    if (output / "metrics.json").exists():
        raise FileExistsError(f"Preserving existing native result: {output}")
    output.mkdir(parents=True, exist_ok=True)
    status = {"started_utc": datetime.now(timezone.utc).isoformat(),
              "condition": CONDITION, "status": "starting",
              "data_root": str(data_root), "checkpoint": str(checkpoint),
              "scope": "full_official_test" if args.limit is None else "smoke_subset",
              "requested_limit": args.limit}
    _write_json(output / "status.json", status)
    try:
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Missing official complete checkpoint: {checkpoint}. No model substitution is permitted.")
        model = bridge.build_model(checkpoint=checkpoint, device=args.device)
        model.eval()
        rows, data_hashes = _verify_manifest(data_root)
        ds, collate = make_dataset(data_root)
        if len(ds) != EXPECTED_TEST_COUNT:
            raise ValueError("Official dataset class length does not match fixed manifest")
        n = len(ds) if args.limit is None else min(args.limit, len(ds))
        if n <= 0:
            raise ValueError("--limit must be positive")
        eval_ds = ds if args.limit is None else Subset(ds, range(n))
        loader = DataLoader(eval_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers, collate_fn=collate,
                            pin_memory=args.device.startswith("cuda"))
        auc_fn = None if args.skip_auc else _official_auc()
        source_paths = [Path(__file__), Path(bridge.__file__),
                        bridge.OFFICIAL_DIR / "utils/infer_engine.py",
                        bridge.OFFICIAL_DIR / "utils/img_utils.py",
                        bridge.OFFICIAL_DIR / "utils/utils.py"]
        source_paths += sorted((bridge.OFFICIAL_DIR / "gfiemodel").glob("*.py"))
        provenance = {
            "condition": CONDITION, "official_commit": bridge.OFFICIAL_COMMIT,
            "checkpoint_sha256": model.gfie_checkpoint_sha256,
            "checkpoint_epoch": model.gfie_checkpoint_epoch,
            "source_sha256": {str(p.relative_to(ROOT)): bridge.sha256(p) for p in source_paths},
            "data": data_hashes, "torch_version": torch.__version__,
            "numpy_version": np.__version__, "device": args.device,
            "geometry_unit": "metres", "test_manifest_count": len(ds),
            "evaluated_requested_count": n, "batch_size": args.batch_size,
            "workers": args.workers, "auc_enabled": auc_fn is not None,
            "native_decoder": "verbatim strategy3dGazeFollowing with ratio=0.1; includes original zero-depth behavior",
            "angle_numerical_adjustment": "clip cosine to [-1,1] before arccos; out-of-range count and exact-native NaN count are recorded",
            "selection": "All 6281 official test rows, original order, no temporal subsampling or input filtering"}
        _write_json(output / "provenance.json", provenance)
        predictions = output / "predictions.jsonl"
        started = time.monotonic()
        all_ed, all_l2, all_angle, all_head_angle, all_auc = [], [], [], [], []
        cosine_clipped = native_angle_nan = zero_or_invalid_points = 0
        index = 0
        with predictions.open("w") as f, torch.inference_mode():
            for data in loader:
                batch = [data[k].to(args.device, non_blocking=True)
                         for k in ("simg", "himg", "headloc", "matrixT")]
                result = model(*batch)
                heatmaps = result["pred_heatmap"][:, 0].detach().cpu().numpy()
                directions = result["pred_gazevector"].detach().cpu().numpy()
                for b in range(len(heatmaps)):
                    dmap = data["depthmap"][b]
                    eye = data["eye3d"][b]
                    native = bridge.decode3d_official_exact(
                        heatmaps[b], directions[b], dmap, ds.camerapara, eye)
                    point = np.asarray(native["pred_gazetarget_3d"]).reshape(3)
                    point_direction = np.asarray(native["pred_gazevector"]).reshape(3)
                    uv = np.asarray(native["pred_gazetarget_2d"]).reshape(2)
                    gt_point = data["gt_gaze_target3d"][b]
                    gt_direction = data["gt_gaze_vector"][b]
                    gt_uv = data["gt_gaze_target2d"][b]
                    ed = float(np.linalg.norm(point - gt_point))
                    l2 = float(np.linalg.norm(uv - gt_uv))
                    cosine = float(np.dot(point_direction, gt_direction))
                    if np.isfinite(cosine) and not -1 <= cosine <= 1:
                        cosine_clipped += 1
                    with np.errstate(invalid="ignore"):
                        exact_angle = float(np.degrees(np.arccos(cosine)))
                    native_angle_nan += int(not np.isfinite(exact_angle))
                    angle = float(np.degrees(np.arccos(np.clip(cosine, -1, 1))))
                    head_cos = np.dot(directions[b], gt_direction) / max(
                        np.linalg.norm(directions[b]) * np.linalg.norm(gt_direction), 1e-12)
                    head_angle = float(np.degrees(np.arccos(np.clip(head_cos, -1, 1))))
                    invalid_point = not np.isfinite(point).all() or point[2] <= 0
                    zero_or_invalid_points += int(invalid_point)
                    sample_auc = None
                    if auc_fn is not None:
                        sample_auc = float(auc_fn(
                            np.asarray([gt_uv]), heatmaps[b:b+1],
                            [np.array([dmap.shape[1], dmap.shape[0]])]))
                        all_auc.append(sample_auc)
                    item = {"official_row": index,
                            "scene_id": int(float(rows[index]["scene_id"])),
                            "frame_id": int(float(rows[index]["frame_id"])),
                            "eye_input_annotated_camera_m": eye,
                            "gt_gaze_camera_m": gt_point, "pred_gaze_camera_m": point,
                            "gt_gaze_uv_normalized": gt_uv, "pred_gaze_uv_normalized": uv,
                            "network_direction_camera": directions[b],
                            "native_decoded_direction_camera": point_direction,
                            "error_3d_m": ed, "error_2d_normalized": l2,
                            "native_decoded_angle_deg_clipped": angle,
                            "native_decoded_angle_deg_exact": exact_angle,
                            "network_direction_angle_deg": head_angle,
                            "auc_native": sample_auc,
                            "native_zero_or_invalid_point": bool(invalid_point)}
                    f.write(json.dumps(_jsonable(item), allow_nan=False) + "\n")
                    all_ed.append(ed); all_l2.append(l2); all_angle.append(angle); all_head_angle.append(head_angle)
                    index += 1
                f.flush()
                status.update(status="running", processed=index, requested=n,
                              elapsed_seconds=time.monotonic() - started)
                _write_json(output / "status.json", status)
                print(json.dumps({"processed": index, "requested": n,
                                  "elapsed_seconds": round(time.monotonic() - started, 2)}), flush=True)
        if index != n:
            raise RuntimeError(f"Only evaluated {index}/{n} requested official rows")
        metrics = {
            "condition": CONDITION, "scope": status["scope"],
            "test_manifest_count": len(ds), "evaluated_count": index,
            "no_input_filtering": True, "data_coverage": index / len(ds),
            "error_3d_m": _summary(all_ed),
            "error_3d_cm": _summary(np.array(all_ed) * 100),
            "error_2d_normalized": _summary(all_l2),
            "native_decoded_angle_deg_clipped": _summary(all_angle),
            "network_direction_angle_deg": _summary(all_head_angle),
            "auc_native": _summary(all_auc) if auc_fn is not None else None,
            "native_zero_or_invalid_point_count": zero_or_invalid_points,
            "cosine_clipped_count": cosine_clipped, "exact_native_angle_nan_count": native_angle_nan,
            "predictions_sha256": bridge.sha256(predictions),
            "provenance_sha256": bridge.sha256(output / "provenance.json"),
            "elapsed_seconds": time.monotonic() - started,
            "completed_utc": datetime.now(timezone.utc).isoformat(),
            "note": "Native GFIE decoder may return an invalid zero point; such rows remain in native metrics and are counted. This benchmark is not the MVGT abstention protocol."}
        _write_json(output / "metrics.json", metrics)
        status.update(status="complete", metrics_path=str(output / "metrics.json"))
        _write_json(output / "status.json", status)
        print(json.dumps(_jsonable(metrics), ensure_ascii=False, indent=2))
        return metrics
    except Exception as e:
        status.update(status="failed", error_type=type(e).__name__, error=str(e),
                      failed_utc=datetime.now(timezone.utc).isoformat())
        _write_json(output / "status.json", status)
        raise

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", default=str(ROOT / "data/gfie_v1"))
    p.add_argument("--checkpoint", default=str(bridge.DEFAULT_CHECKPOINT))
    p.add_argument("--output", default=str(ROOT / "outputs/gfie_mvgt_v1/native_gfie_check" /
                   datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")))
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=None,
                   help="Prefix subset for smoke only; output is explicitly not a full benchmark")
    p.add_argument("--skip-auc", action="store_true",
                   help="Skip expensive original-resolution AUC; metric is explicitly null")
    args = p.parse_args()
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    run(args)

if __name__ == "__main__":
    main()
