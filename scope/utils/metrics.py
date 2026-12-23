"""Paper metrics for saved predictions. All 2D coordinates are normalized."""

from collections import defaultdict
from functools import lru_cache

import numpy as np
from PIL import Image


def average_precision(labels, scores):
    y, s = np.asarray(labels), np.asarray(scores, float)
    if y.shape != s.shape or not np.isin(y, [0, 1]).all() or not np.isfinite(s).all():
        raise ValueError("Expected finite scores and binary labels")
    if not y.sum():
        raise ValueError("AP requires a positive label")
    order = np.argsort(-s, kind="stable")
    # One precision/recall step per distinct threshold, including tied scores.
    ends = np.r_[np.flatnonzero(np.diff(s[order])), len(s) - 1]
    tp = np.cumsum(y[order])[ends]
    return float(np.dot(np.diff(np.r_[0, tp]), tp / (ends + 1)) / tp[-1])


@lru_cache(maxsize=4)
def pixel_map(width, height):
    axis = np.arange(64, dtype=np.float32)

    def indices(size):
        return np.asarray(Image.fromarray(axis[None]).resize((size, 1), 0), int).ravel()

    x, y = indices(width), indices(height)
    counts = np.outer(np.bincount(y, minlength=64), np.bincount(x, minlength=64))
    return x, y, counts


def heatmap_scores(heatmap, target, size=(1920, 1080)):
    """Single-positive ROC AUC after nearest resize, and argmax/64 L2."""
    width, height = size
    h = np.asarray(heatmap)
    u, v = target
    if h.shape != (64, 64) or not np.isfinite(h).all() or not (0 <= u <= 1 and 0 <= v <= 1):
        raise ValueError("Expected a finite 64x64 heatmap and a normalized target")
    x, y, counts = pixel_map(width, height)
    score = h[y[min(int(v * height), height - 1)], x[min(int(u * width), width - 1)]]
    auc = (counts[h < score].sum() + 0.5 * (counts[h == score].sum() - 1)) / (width * height - 1)
    peak = np.array(np.unravel_index(h.argmax(), h.shape)[::-1]) / 64
    return float(auc), float(np.linalg.norm(peak - np.asarray(target, np.float32)))


def candidate_heatmap(frame, probabilities):
    """Project each candidate's 0.05-scene-scale Gaussian to the first camera."""
    import torch

    intrinsic, pose = frame["K"][0].float(), frame["RT"][0].float()
    xyz = frame["query_xyz_m"].float() @ pose[:, :3].T + pose[:, 3]
    size = frame["image_hw"][0].flip(0)
    z = xyz[:, 2]
    uv = (xyz @ intrinsic.T)[:, :2] / z[:, None].clamp_min(1e-6) / size
    valid = (z > 0) & ((uv >= 0) & (uv <= 1)).all(1) & (probabilities > 0)
    axis = torch.arange(64, device=z.device) + 0.5
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    spread = 0.05 * frame["scene_scale_m"] / z[valid, None]
    sigma = (intrinsic.diagonal()[:2] * spread * 64 / size).clamp_min(0.05)
    sx, sy = sigma[:, :, None, None].unbind(1)
    u, v = (64 * uv[valid, :, None, None]).unbind(1)
    gaussian = torch.exp(-((x - u) ** 2 / (2 * sx**2) + (y - v) ** 2 / (2 * sy**2)))
    return (
        (probabilities[valid, None, None] * gaussian / (2 * np.pi * sx * sy)).sum(0).cpu().numpy()
    )


def backproject(uv, depth, intrinsic, inout, valid_range=(0, np.inf)):
    """Return camera XYZ in depth units and an explicit coverage reason."""
    if inout < 0.5:
        return None, "predicted_out"
    h, w = depth.shape
    if not np.all((np.asarray(uv) >= 0) & (np.asarray(uv) < 1)):
        raise ValueError("Heatmap peak outside image")
    x, y = (np.asarray(uv) * [w, h]).astype(int)
    z = depth[y, x]
    reason = "measured"
    if not (np.isfinite(z) and z > 0 and valid_range[0] <= z <= valid_range[1]):
        d = depth[np.isfinite(depth) & (depth > 0)]
        if not len(d):
            return None, "empty_depth"
        z, reason = d.mean(dtype=np.float64), "mean_depth"
    return np.linalg.solve(intrinsic, [x, y, 1]) * z, reason


def pair_metrics(rows):
    """One fold and seed. Average valid pair errors per primary, then per frame."""
    by_view = defaultdict(list)
    seen = set()
    for row in rows:
        key = row["sample_id"], row["primary"], row["secondary"]
        if key in seen or key[1] == key[2]:
            raise ValueError(f"Invalid pair {key}")
        seen.add(key)
        by_view[key[:2]].append(row)
    labels, scores = [], []
    result = dict(pairs=len(seen), views=len(by_view), frames=len({k[0] for k in by_view}))
    for group in by_view.values():
        target = {r["label"] for r in group}
        if len(target) != 1:
            raise ValueError("Disagreement on primary label")
        labels.append(target.pop())
        scores.append(np.mean([r["score"] for r in group]))
    result["ap"] = average_precision(labels, scores)
    for name in ("distance_m", "angle_deg", "dist_2d"):
        frames = defaultdict(list)
        for (frame, _), group in by_view.items():
            values = [
                r[name]
                for r in group
                if r.get(name) is not None and (name == "dist_2d" or r["score"] >= 0.5)
            ]
            if values:
                frames[frame].append(np.mean(values))
        result[name] = float(np.mean([np.mean(v) for v in frames.values()])) if frames else None
        result[name + "_frames"] = len(frames)
    return result


def view_metrics(rows, clip):
    labels, scores, distances, seen = [], [], [], set()
    for r in rows:
        key = r["sample_id"], r["camera"]
        if key in seen:
            raise ValueError(f"Duplicate view {key}")
        seen.add(key)
        labels.append(r["label"])
        scores.append(r["score"])
        if r["visible"] and (not clip or r["z"] > 0):
            uv = np.asarray(r["uv"])
            if np.isfinite(uv).all():
                distances.append(np.linalg.norm((np.clip(uv, 0, 1) if clip else uv) - r["target"]))
    if not distances:
        raise ValueError("No valid projected distances")
    return dict(
        dist_2d=float(np.mean(distances)),
        ap=average_precision(labels, scores),
        dist_views=len(distances),
        ap_views=len(labels),
    )
