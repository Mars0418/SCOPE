"""Verify MVGT Pi3X alignments offline, without loading images or model weights."""

import argparse
import json
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from .multiview import AlignmentError


def verify_alignment(alignment):
    """Apply the MVGT cache builder's thresholds after camera-center alignment."""
    scale = float(alignment["scale"])
    rms = float(alignment["camera_center_relative_rms"])
    angles = np.asarray(alignment["camera_rotation_error_degrees"], dtype=float)
    if not np.isfinite(scale) or scale <= 0:
        raise AlignmentError("Invalid similarity scale")
    if not np.isfinite(rms) or rms < 0:
        raise AlignmentError("Invalid camera-center relative RMS")
    if angles.shape != (6,) or not np.isfinite(angles).all() or (angles < 0).any():
        raise AlignmentError("Expected six finite, nonnegative camera rotation errors")
    if rms > 0.1:
        raise AlignmentError(f"Camera-center relative RMS {rms} exceeds 0.1")
    if angles.max() > 10:
        i = int(angles.argmax())
        raise AlignmentError(f"Camera {i} rotation error {angles[i]} exceeds 10 degrees")
    return rms, float(angles.max())


def records(path):
    """Read the preparation log or the original per-frame geometry caches."""
    if path.is_file() and path.suffix == ".jsonl":
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                yield row["sample_id"], row
        return
    files = sorted(path.rglob("*.npz")) if path.is_dir() else [path]
    for file in files:
        try:
            with np.load(file, allow_pickle=False) as cache:
                alignment = json.loads(str(cache["geometry_alignment_json"].item()))
        except (KeyError, ValueError, OSError, BadZipFile) as exc:
            yield str(file), {"error": str(exc)}
        else:
            yield str(file), {"alignment": alignment}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="alignment.jsonl or original Pi3X NPZ cache tree")
    parser.add_argument("--expect", type=int, help="Require this many distinct frames")
    args = parser.parse_args()
    seen = set()
    failed = 0
    max_rms = max_angle = 0.0
    for sample_id, row in records(args.path):
        if sample_id in seen:
            parser.error(f"Duplicate frame: {sample_id}")
        seen.add(sample_id)
        try:
            if "error" in row:
                raise AlignmentError(row["error"])
            rms, angle = verify_alignment(row["alignment"])
        except (KeyError, ValueError, TypeError) as exc:
            print(json.dumps({"sample_id": sample_id, "error": str(exc)}))
            failed += 1
            continue
        max_rms = max(max_rms, rms)
        max_angle = max(max_angle, angle)
    passed = len(seen) - failed
    print(json.dumps(dict(frames=len(seen), passed=passed, failed=failed,
                          max_accepted_relative_rms=max_rms if passed else None,
                          max_accepted_rotation_deg=max_angle if passed else None)))
    if not seen or (args.expect is not None and len(seen) != args.expect):
        parser.error(f"Unexpected frame count: {len(seen)}")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
