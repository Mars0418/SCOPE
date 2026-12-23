"""Score a single fold and seed of MV-GTE pairs or GaT rays."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from scope.utils.metrics import backproject, pair_metrics


def errors(point, row):
    target, eye = np.asarray(row["target_cm"]), np.asarray(row["eye_cm"])
    a, b = point - eye, target - eye
    if not np.linalg.norm(a) or not np.linalg.norm(b):
        raise ValueError("Undefined target direction")
    return dict(
        distance_m=float(np.linalg.norm(point - target) / 100),
        angle_deg=float(np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b)), a @ b))),
    )


def pairs(rows, root):
    counts, scored = Counter(), []
    for row in rows:
        row["distance_m"] = row["angle_deg"] = None
        if row["score"] < 0.5:
            counts["predicted_out"] += 1
        else:
            depth = np.load(root / row["depth_cm"], allow_pickle=False)
            point, reason = backproject(
                row["peak_uv"], depth, row["K"], row["score"], row.get("range_cm", (0, np.inf))
            )
            counts[reason] += 1
            if point is not None and row.get("target_cm") is not None:
                pose = np.asarray(row["RT"])
                row.update(errors(pose[:, :3].T @ (point - pose[:, 3]), row))
        scored.append(row)
    return dict(pair_metrics(scored), reasons=dict(counts))


def rays(rows, root):
    full, hits = [], []
    seen = set()
    for row in rows:
        if row["sample_id"] in seen:
            raise ValueError("Duplicate ray")
        seen.add(row["sample_id"])
        eye, direction = np.asarray(row["eye_cm"]), np.asarray(row["direction"], float)
        if not np.isfinite(direction).all() or not np.linalg.norm(direction):
            raise ValueError("Invalid ray")
        direction /= np.linalg.norm(direction)
        points = np.load(root / row["cloud_cm"], allow_pickle=False)
        vectors = points[np.isfinite(points).all(1)].astype(float) - eye
        radius = np.linalg.norm(vectors, axis=1)
        end = np.percentile(radius, 95)
        start = max(15.0, 0.03 * row["scale_cm"])
        t = vectors @ direction
        normal = np.linalg.norm(vectors - t[:, None] * direction, axis=1)
        valid = (t >= start) & (t <= end) & (radius > 15) & (radius <= end)
        valid &= normal <= t * np.tan(np.deg2rad(1.0))
        distance = t[valid].min() if valid.any() else end
        result = errors(eye + direction * distance, row)
        full.append(result)
        if valid.any():
            hits.append(result)
    if not full:
        raise ValueError("No rays")

    def mean(records):
        return {k: float(np.mean([r[k] for r in records])) for k in full[0]}

    return dict(mean(full), frames=len(full), hits=len(hits), hit_only=mean(hits) if hits else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=["pairs", "rays"])
    parser.add_argument("file", type=Path)
    parser.add_argument("--fold", required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    with args.file.open() as stream:
        evaluate = pairs if args.method == "pairs" else rays
        result = evaluate(map(json.loads, stream), args.file.parent)
    print(json.dumps(dict(result, seed=args.seed, fold=args.fold), allow_nan=False))
