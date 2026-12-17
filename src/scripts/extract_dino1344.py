"""S1: DINOv2-L/14 at 1344x1008, frozen, same normalization as the 896 arm.
No gaze labels are consumed. One view per GPU forward limits peak memory.
Full float32 inference -> float16 caches; atomic, configuration-checked resume.
"""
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

ROOT = Path("/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src/scripts"))
os.environ["XFORMERS_DISABLED"] = "1"
from cvgte.adapters import asset_paths, local_hub_only
from extract_encoder_features import scaled_undistort, norm

OUT = ROOT / "outputs/encoder_features_v2"
W, H = 1344, 1008
CONFIG = dict(encoder="dinov2_vitl14", width=W, height=H,
              patch_grid=[H // 14, W // 14], inference_dtype="float32",
              cache_dtype="float16", interpolation="area", view_batch=1)

def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def json_atomic(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    tmp.replace(path)

@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("scene", choices=["Commons", "Kitchen", "Lab", "Shop"])
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()
    mf = ROOT / f"outputs/surface_sampling_gt_pi3x/full/shards/{args.scene}/manifest.jsonl"
    rows = [json.loads(l) for l in mf.read_text().splitlines()]
    selected = rows[:args.limit] if args.limit else rows
    dest = OUT / "dino1344"
    dest.mkdir(parents=True, exist_ok=True)
    weight = asset_paths(ROOT, ["dino"])["dino"]
    config = dict(CONFIG, weight_sha256=sha(weight))
    signature = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    vendor = ROOT / "src/vendor"
    with local_hub_only(vendor) as load:
        model = load(str(vendor / "dinov2"), "dinov2_vitl14",
                     source="local", pretrained=False)
    model.load_state_dict(torch.load(weight, map_location="cpu", weights_only=True), strict=True)
    model = model.eval().cuda()
    torch.cuda.reset_peak_memory_stats()
    start = time.time()
    done = 0
    for r in selected:
        sid = r["sample_id"]
        path = dest / (sid.replace("/", "__") + ".npz")
        if path.exists():
            with np.load(path) as old:
                if str(old["config_signature"]) != signature:
                    raise RuntimeError(f"Cache configuration mismatch: {path}")
                if tuple(old["semantic"].shape) != (len(r["views"]), 1024, H//14, W//14):
                    raise RuntimeError(f"Cache shape mismatch: {path}")
            done += 1
            continue
        features = []
        for view in r["views"]:
            raw = cv2.imread(view["image"], cv2.IMREAD_COLOR)
            if raw is None:
                raise FileNotFoundError(view["image"])
            raw = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
            x = norm(scaled_undistort(raw, view, W, H),
                     [.485, .456, .406], [.229, .224, .225])
            f = model.forward_features(x)["x_norm_patchtokens"]
            f = f.reshape(1, H//14, W//14, 1024).permute(0, 3, 1, 2)
            if not torch.isfinite(f).all():
                raise ValueError(f"Nonfinite feature: {sid}")
            features.append(f[0].half().cpu().numpy())
        arr = np.stack(features)
        tmp = path.with_suffix(".npz.tmp")
        with open(tmp, "wb") as out:
            np.savez(out, semantic=arr, config_signature=signature, sample_id=sid)
        tmp.replace(path)
        done += 1
        if done == 1 or done % 25 == 0:
            print(json.dumps(dict(scene=args.scene, done=done, total=len(selected),
                  seconds=round(time.time()-start, 2), shape=list(arr.shape),
                  peak_gpu_gib=torch.cuda.max_memory_allocated()/2**30)), flush=True)
        json_atomic(OUT / f"extract_{args.scene}.json",
                    dict(status="running", scene=args.scene, done=done, total=len(selected),
                         limited=bool(args.limit), config=config, signature=signature,
                         seconds=time.time()-start, manifest_sha256=sha(mf)))
    json_atomic(OUT / f"extract_{args.scene}.json",
                dict(status="smoke_complete" if args.limit else "complete",
                     scene=args.scene, done=done, total=len(selected), limited=bool(args.limit),
                     config=config, signature=signature, manifest_sha256=sha(mf),
                     peak_gpu_gib=torch.cuda.max_memory_allocated()/2**30,
                     seconds=time.time()-start))
    print("COMPLETE", args.scene, done, flush=True)

if __name__ == "__main__":
    main()
