"""Compute one fold's metrics from prepared frames with original evaluation labels."""

import json

import numpy as np
import torch

from .utils.metrics import candidate_heatmap, heatmap_scores, view_metrics


def project(point, camera):
    import cv2

    pose = np.asarray(camera["RT"], float)
    xyz = pose[:, :3] @ point + pose[:, 3]
    distortion = np.asarray(camera.get("distortion", []), float)
    uv, _ = cv2.projectPoints(
        xyz, np.zeros(3), np.zeros(3), np.asarray(camera["K"], float), distortion
    )
    return uv.ravel() / camera["image_wh"], xyz[2]


@torch.inference_mode()
def score(model, paths, args):
    distances, angles, views, heatmaps = [], [], [], []
    seen = set()
    for path in paths:
        label = json.loads(path.with_suffix(".json").read_text())
        sid = label["sample_id"]
        if sid in seen:
            raise ValueError(f"Duplicate sample {sid}")
        seen.add(sid)
        with np.load(path, allow_pickle=False) as z:
            x = {k: torch.as_tensor(z[k], device=args.device) for k in z.files}
        pred = model({k: v[None] for k, v in x.items()})
        point = pred["gaze_xyz_m"][0].cpu().numpy().astype(float)
        if label.get("target_valid", True):
            eye = x["eye_xyz"].cpu().numpy()
            target = np.asarray(label["target_xyz"], float)
            a, b = point - eye, target - eye
            if not np.linalg.norm(a) or not np.linalg.norm(b):
                raise ValueError(f"Undefined direction for {sid}")
            distances.append(np.linalg.norm(point - target) / 100)
            angles.append(np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b)), a @ b)))
        if args.dataset == "gfie":
            heat = candidate_heatmap(x, pred["probabilities"][0])
            heatmaps.append(
                heatmap_scores(heat, label["gaze_uv"], label.get("image_wh", [1920, 1080]))
            )
        else:
            for i, camera in enumerate(label["eval_views"]):
                uv, z = project(point, camera)
                views.append(
                    dict(
                        sample_id=sid,
                        camera=camera["name"],
                        uv=uv,
                        z=z,
                        target=camera["target_uv"],
                        visible=camera["visible"],
                        score=pred["inout_probability"][0, i].item(),
                        label=camera["inout"],
                    )
                )
    if not distances:
        raise ValueError("No valid 3D targets")
    result = dict(
        seed=args.seed,
        fold=args.fold,
        frames=len(paths),
        valid=len(distances),
        distance_m=float(np.mean(distances)),
        angle_deg=float(np.mean(angles)),
    )
    if heatmaps:
        result["auc"], result["l2"] = map(float, np.mean(heatmaps, axis=0))
    else:
        result.update(view_metrics(views, args.dataset == "mvgt"))
    return result
