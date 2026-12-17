"""Small CPU interface checks, input/label isolation and five-slot cache validation."""
from __future__ import annotations
import argparse
import collections
import hashlib
import json
import math
import numpy as np
from . import inputs

FORBIDDEN_FEATURE_KEYS = frozenset({
    "target_xyz_m", "target_xyz", "target_3d", "gaze_gt_master_m", "gaze_gt_scene_m",
    "ray_unit_master", "recorded_point_master_m", "recovered_point_master_m",
    "recorded_distance_m", "recovered_distance_m", "exo_depth_members", "diagnostics_only",
    "eye_annotation_master_m", "old_gaze_origin_master_m", "target_valid", "labels", "gt",
})


def assert_input_row(row):
    if set(row) != inputs.INPUT_KEYS:
        raise ValueError("Input row is not the exact approved whitelist: " + str(sorted(set(row) ^ inputs.INPUT_KEYS)))
    if row["split"] not in inputs.SPLITS:
        raise ValueError("Unexpected split")
    eye = np.asarray(row["eye_device_master_m"], dtype=np.float64)
    if eye.shape != (3,) or not np.isfinite(eye).all():
        raise ValueError("Invalid device-eye input")
    slots = []
    for view in row["views"]:
        if set(view) != inputs.VIEW_KEYS:
            raise ValueError("Unexpected view fields")
        slot = int(view["slot"])
        if slot not in range(5) or view["camera"] != inputs.SLOTS[slot]:
            raise ValueError("Wrong fixed camera slot")
        slots.append(slot)
        if view["rgb_entry"][-1] != row["exo_rgb_members"][view["camera"]]:
            raise ValueError("RGB member disagrees with input index")
        if not view["rgb_entry"][-1].startswith("kinect_color/"):
            raise ValueError("Non-RGB archive member in input")
        for key, shape in (("K", (3, 3)), ("RT", (3, 4))):
            value = np.asarray(view[key])
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError("Invalid input camera array: " + key)
    if slots != sorted(set(slots)) or len(slots) < 2:
        raise ValueError("Camera slots must be unique and canonical")
    if set(row["exo_rgb_members"]) != {v["camera"] for v in row["views"]}:
        raise ValueError("RGB member/view mismatch")
    return True


def _finite(value):
    value = np.asarray(value)
    return np.isfinite(value).all() if np.issubdtype(value.dtype, np.number) else True


def validate_arrays(row, arrays):
    """Validate extractor output; never reads targets or sensor gaze directions."""
    assert_input_row(row)
    forbidden = FORBIDDEN_FEATURE_KEYS & set(arrays)
    if forbidden:
        raise ValueError("Ground truth or measured depth leaked to cache: " + str(sorted(forbidden)))
    required = {"semantic", "depth_m", "depth_valid", "K", "RT", "image_hw", "eye_xyz_m",
                "scene_scale_m", "direction_world", "rays_world", "points_per_ray",
                "distance_interval_m", "head_available", "view_available", "pseudo_uv",
                "pseudo_location_valid", "pseudo_inout_valid", "pseudo_inout", "camera_directions_gat", "valid"}
    if required - set(arrays):
        raise ValueError("Missing extractor arrays: " + str(sorted(required - set(arrays))))
    expected_views = np.array([name in row["exo_rgb_members"] for name in inputs.SLOTS], dtype=bool)
    if not np.array_equal(np.asarray(arrays["view_available"], dtype=bool), expected_views):
        raise ValueError("View mask differs from source RGB views")
    shapes = {"semantic": (5, 1024, 32, 32), "depth_m": (5, 448, 448), "depth_valid": (5, 448, 448),
              "K": (5, 3, 3), "RT": (5, 3, 4), "image_hw": (5, 2), "eye_xyz_m": (3,),
              "direction_world": (3,), "rays_world": (25, 3), "distance_interval_m": (2,),
              "head_available": (5,), "view_available": (5,), "pseudo_uv": (5, 2),
              "pseudo_location_valid": (5,), "pseudo_inout_valid": (5,), "pseudo_inout": (5,),
              "camera_directions_gat": (5, 3), "valid": (5, 1200)}
    for key, shape in shapes.items():
        value = np.asarray(arrays[key])
        if value.shape != shape or not _finite(value):
            raise ValueError("Malformed/nonfinite feature: " + key)
    if not np.allclose(arrays["eye_xyz_m"], row["eye_device_master_m"], rtol=0, atol=2e-6):
        raise ValueError("Device eye was replaced or triangulated")
    if not np.allclose(np.linalg.norm(arrays["rays_world"], axis=1), 1, rtol=0, atol=2e-5):
        raise ValueError("Sampling rays are not unit vectors")
    if abs(float(np.linalg.norm(arrays["direction_world"])) - 1) > 2e-5:
        raise ValueError("Predicted fused direction is not unit length")
    interval = np.asarray(arrays["distance_interval_m"])
    if interval[0] < 0 or interval[1] <= interval[0] or int(arrays["points_per_ray"]) != 48:
        raise ValueError("Invalid ray sampling interval/count")
    if not math.isfinite(float(arrays["scene_scale_m"])) or float(arrays["scene_scale_m"]) <= 0:
        raise ValueError("Invalid metric scene scale")
    if np.any(np.asarray(arrays["image_hw"]) != 448):
        raise ValueError("Canonical camera size must be 448x448")
    for key in ("depth_valid", "head_available", "view_available", "pseudo_location_valid", "pseudo_inout_valid", "valid"):
        if np.asarray(arrays[key]).dtype != np.bool_:
            raise ValueError("Mask must have bool dtype: " + key)
    if np.asarray(arrays["semantic"]).dtype != np.float16 or np.asarray(arrays["depth_m"]).dtype != np.float16:
        raise ValueError("Full semantic/depth cache must use the planned FP16 storage")
    absent = ~expected_views
    for key in ("semantic", "depth_m", "depth_valid", "head_available", "pseudo_location_valid", "pseudo_inout_valid", "valid"):
        if np.any(np.asarray(arrays[key])[absent]):
            raise ValueError("Absent camera is not correctly masked/zeroed: " + key)
    if absent.any():
        if not np.allclose(np.asarray(arrays["K"])[absent], np.eye(3)):
            raise ValueError("Missing K must be identity")
        if not np.allclose(np.asarray(arrays["RT"])[absent], np.c_[np.eye(3), np.zeros(3)]):
            raise ValueError("Missing RT must be [I|0]")
    for view in row["views"]:
        if not np.allclose(np.asarray(arrays["RT"])[view["slot"]], view["RT"], rtol=0, atol=2e-6):
            raise ValueError("Cached camera transform differs from exact official inverse")
    if not np.asarray(arrays["valid"]).any():
        raise ValueError("No visible input-only candidate projections")
    return {"sample_id": row["sample_id"], "views": int(expected_views.sum()),
            "heads": int(np.asarray(arrays["head_available"]).sum()),
            "input_projection_entries": int(np.asarray(arrays["valid"]).sum()),
            "device_eye_preserved": True, "fixed_five_slots": True, "label_fields_absent": True}


validate_feature_arrays = validate_arrays


def shard_coverage(rows, shards, records=None):
    """Audit modulo shard assignment; optional final records must cover every ID."""
    if not isinstance(shards, int) or shards <= 0:
        raise ValueError("Invalid shard count")
    ids = [row["sample_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate sample in shard source")
    groups = [ids[i::shards] for i in range(shards)]
    if sum(map(len, groups)) != len(ids):
        raise ValueError("Incomplete shard coverage")
    if records is not None:
        actual = [row["sample_id"] for row in records]
        if len(actual) != len(set(actual)) or set(actual) != set(ids):
            raise ValueError("Final shard records are duplicated, missing, or unexpected")
    return {"samples": len(ids), "shards": shards, "counts": list(map(len, groups)),
            "ordered_id_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
            "complete_records_checked": records is not None}


def cpu_preflight(shards=16):
    rows = inputs.load_inputs()
    split_records = collections.defaultdict(set)
    counts = collections.Counter()
    for row in rows:
        assert_input_row(row)
        counts[row["split"]] += 1
        split_records[row["split"]].add(row["recording"])
    if dict(counts) != inputs.EXPECTED_COUNTS:
        raise ValueError("Incorrect full-cohort counts")
    if any(split_records[a] & split_records[b] for a, b in (("train", "val"), ("train", "test"), ("val", "test"))):
        raise ValueError("Recording leakage across official splits")
    pilot = inputs.pilot_rows()
    if len({r["room"] for r in pilot}) != 10 or {r["split"] for r in pilot} != set(inputs.SPLITS):
        raise ValueError("Pilot misses a room or split")
    if not {3, 5} <= {len(r["views"]) for r in pilot}:
        raise ValueError("Pilot misses three/five-view padding cases")
    for field in ("target_xyz_m", "ray_unit_master", "exo_depth_members"):
        poisoned = dict(pilot[0], **{field: [0, 0, 0]})
        try:
            assert_input_row(poisoned)
        except ValueError:
            pass
        else:
            raise AssertionError("Whitelist accepted injected label field: " + field)
    return {"status": "passed", "counts": dict(counts),
            "recordings": {s: len(v) for s, v in split_records.items()},
            "pilot": [{k: r[k] for k in ("sample_id", "room", "split")} for r in pilot],
            "pilot_rooms": 10, "pilot_three_and_five_views": True,
            "input_whitelist_poison_checks": True, "shards": shard_coverage(rows, shards)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shards", type=int, default=16)
    args = parser.parse_args()
    print(json.dumps(cpu_preflight(args.shards), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
