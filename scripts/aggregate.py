"""Aggregate a JSONL of per-fold results, requiring full fold and seed coverage."""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml


def aggregate(rows, folds, seeds):
    groups = {}
    for row in rows:
        key = row["seed"], row["fold"]
        if key in groups:
            raise ValueError(f"Duplicate result {key}")
        groups[key] = row
    if set(groups) != {(s, f) for s in seeds for f in folds}:
        raise ValueError("Missing or unexpected seed/fold")
    fields = ("distance_m", "angle_deg", "dist_2d", "ap", "auc", "l2")
    metrics = [k for k in fields if any(k in r for r in groups.values())]
    if not metrics or any(not np.isfinite(float(r[k])) for k in metrics for r in groups.values()):
        raise ValueError("Expected finite metric values in every fold")
    by_seed = {
        s: {k: float(np.mean([groups[s, f][k] for f in folds])) for k in metrics} for s in seeds
    }
    return dict(
        per_seed=by_seed,
        mean={k: float(np.mean([v[k] for v in by_seed.values()])) for k in metrics},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config", type=Path)
    p.add_argument("results", type=Path)
    a = p.parse_args()
    cfg = yaml.safe_load(a.config.read_text())
    with a.results.open() as stream:
        print(json.dumps(aggregate(map(json.loads, stream), cfg["folds"], cfg["seeds"]), indent=2))
