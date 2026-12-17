"""Per-view GFIE -> MVGT metrics with failure-preserving denominators.

All coordinates are world-frame metres. One row represents one synchronized
sample and one camera; rows are never averaged or selected within a sample.

Row contract (keys may have additional metadata):
    sample_id, camera_id, scene: nonempty string/integer identifiers
    target_world_m: finite length-three vector, or None for missing GT
    gt_eye_world_m: finite length-three vector, or None
    predicted_world_m: finite length-three vector, or None for no prediction
    direct_direction_world: finite nonzero length-three direction, or None
    input_status: nonempty string (e.g. ok, missing_head, invalid_depth)
    target_in_frame: True, False, or None, fixed from GT projection
    failure_reason: optional string for a missing/invalid point prediction
    gt_exclusion_reason: optional string for missing/invalid target GT

Only target GT validity determines the point-metric denominator. In particular,
input_status is diagnostic and never filters rows. There is deliberately no
model-controlled gt_evaluable option. A false gt_evaluable attached to a valid
target is rejected, as is a true flag attached to an invalid target.

IMPORTANT: The caller must join predictions against the complete, frozen view
manifest before calling summarize. Missing predictions must become null rows.
This module cannot infer rows deleted upstream. Call validate_manifest_keys
against that manifest before accepting any report.

Angle metrics are separate:
  point_derived: angle(predicted_point - annotated_eye, GT_point - annotated_eye)
  direct_direction: angle(network_world_direction, GT_point - annotated_eye)
The annotated eye is for evaluation only, never passed into model inputs.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import math
import statistics
from typing import Any, Iterable, Mapping, Sequence

Row = Mapping[str, Any]
_EPS_M = 1e-12


def _vector(value: Any) -> tuple[float, float, float] | None:
    if value is None or isinstance(value, (str, bytes, Mapping)):
        return None
    try:
        if len(value) != 3:
            return None
        v = tuple(float(x) for x in value)
    except (TypeError, ValueError, OverflowError):
        return None
    return v if all(math.isfinite(x) for x in v) else None


def _difference(a: Sequence[float], b: Sequence[float]) -> tuple[float, ...]:
    return tuple(x - y for x, y in zip(a, b))


def _unit(v: Sequence[float] | None) -> tuple[float, ...] | None:
    if v is None:
        return None
    norm = math.hypot(*v)
    if not math.isfinite(norm) or norm <= _EPS_M:
        return None
    return tuple(x / norm for x in v)


def angle_degrees(a: Any, b: Any) -> float | None:
    """Stable [0,180] angle; None for missing, non-finite or zero vectors."""
    u, v = _unit(_vector(a)), _unit(_vector(b))
    if u is None or v is None:
        return None
    cross = (
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    )
    dot = sum(x * y for x, y in zip(u, v))
    return math.degrees(math.atan2(math.hypot(*cross), dot))


def row_key(row: Row) -> tuple[str, str, str]:
    """Canonical unique view key: scene, synchronized sample, camera."""
    values = []
    for field in ("scene", "sample_id", "camera_id"):
        value = row.get(field)
        if value is None or isinstance(value, (dict, list, tuple, bool)):
            raise ValueError(f"Missing or invalid {field}: {value!r}")
        value = str(value)
        if not value:
            raise ValueError(f"Empty {field}")
        values.append(value)
    return tuple(values)


def validate_manifest_keys(
    prediction_rows: Iterable[Row], manifest_rows: Iterable[Row]
) -> dict[str, int | bool]:
    """Fail if either list duplicates a key or prediction coverage differs.

    Prediction rows must include failed inputs as null-output rows. Equality of
    keys prevents a report from silently improving by dropping failed views.
    Metadata/GT hashes should additionally be verified by the experiment runner.
    """
    def collect(rows: Iterable[Row], label: str) -> set[tuple[str, str, str]]:
        keys = set()
        for row in rows:
            key = row_key(row)
            if key in keys:
                raise ValueError(f"Duplicate {label} view key: {key}")
            keys.add(key)
        return keys

    actual, expected = collect(prediction_rows, "prediction"), collect(manifest_rows, "manifest")
    missing, extra = expected - actual, actual - expected
    if missing or extra:
        raise ValueError(
            f"Prediction/manifest mismatch: missing={len(missing)} extra={len(extra)}; "
            f"first_missing={sorted(missing)[:3]} first_extra={sorted(extra)[:3]}"
        )
    return {"passed": True, "manifest_view_count": len(expected), "prediction_row_count": len(actual)}


def _fraction(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _stats(values: list[float]) -> dict[str, int | float | None]:
    return {
        "count": len(values),
        "mean": statistics.fmean(values) if values else None,
        "median": statistics.median(values) if values else None,
    }


def _normalize_row(row: Row) -> dict[str, Any]:
    key = row_key(row)
    required = (
        "target_world_m", "gt_eye_world_m", "predicted_world_m",
        "direct_direction_world", "input_status", "target_in_frame",
    )
    missing = [name for name in required if name not in row]
    if missing:
        raise ValueError(f"{key}: missing required keys {missing}")
    status = row["input_status"]
    if not isinstance(status, str) or not status:
        raise ValueError(f"{key}: input_status must be a nonempty string")
    in_frame = row["target_in_frame"]
    if in_frame is not None and not isinstance(in_frame, bool):
        raise ValueError(f"{key}: target_in_frame must be True, False or None")

    target = _vector(row["target_world_m"])
    eye = _vector(row["gt_eye_world_m"])
    predicted = _vector(row["predicted_world_m"])
    direct = _unit(_vector(row["direct_direction_world"]))
    eligible = target is not None
    if "gt_evaluable" in row:
        if not isinstance(row["gt_evaluable"], bool) or row["gt_evaluable"] != eligible:
            raise ValueError(f"{key}: gt_evaluable disagrees with target GT validity")
    distance_m = math.dist(predicted, target) if eligible and predicted is not None else None
    if distance_m is not None and not math.isfinite(distance_m):
        distance_m = None
    reference = _unit(_difference(target, eye)) if eligible and eye is not None else None
    point_angle = (
        angle_degrees(_difference(predicted, eye), reference)
        if predicted is not None and reference is not None else None
    )
    direct_angle = angle_degrees(direct, reference) if reference is not None else None
    if row["predicted_world_m"] is None:
        output_failure = "missing_prediction"
    elif predicted is None:
        output_failure = "nonfinite_or_malformed_prediction"
    elif eligible and distance_m is None:
        output_failure = "nonfinite_point_error"
    else:
        output_failure = None
    supplied_reason = row.get("failure_reason")
    reason = str(supplied_reason) if supplied_reason else (status if status != "ok" else output_failure)
    return {
        "key": key, "scene": key[0], "sample_id": key[1], "camera_id": key[2],
        "input_status": status, "in_frame": (
            "in_frame" if in_frame is True else "out_of_frame" if in_frame is False else "unknown"
        ),
        "eligible": eligible, "angle_eligible": reference is not None,
        "distance_m": distance_m, "point_angle_deg": point_angle,
        "direct_angle_deg": direct_angle, "output_failure": output_failure,
        "failure_reason": reason,
        "gt_exclusion_reason": str(row.get("gt_exclusion_reason") or (
            "missing_target_gt" if row["target_world_m"] is None else "nonfinite_or_malformed_target_gt"
        )),
    }


def _group_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    eligible = [row for row in rows if row["eligible"]]
    angles = [row for row in eligible if row["angle_eligible"]]
    points = [row for row in eligible if row["distance_m"] is not None]
    n, n_angles = len(eligible), len(angles)
    errors_cm = [100.0 * row["distance_m"] for row in points]
    successes = {
        "25cm": sum(row["distance_m"] <= 0.25 for row in points),
        "50cm": sum(row["distance_m"] <= 0.50 for row in points),
    }
    point_angles = [row["point_angle_deg"] for row in angles if row["point_angle_deg"] is not None]
    direct_angles = [row["direct_angle_deg"] for row in angles if row["direct_angle_deg"] is not None]
    failures = [row for row in eligible if row["distance_m"] is None]
    result = {
        "n_rows": len(rows),
        "n_synchronized_samples": len({(row["scene"], row["sample_id"]) for row in rows}),
        "n_gt_evaluable": n,
        "n_gt_excluded": len(rows) - n,
        "gt_exclusion_counts": dict(sorted(Counter(
            row["gt_exclusion_reason"] for row in rows if not row["eligible"]
        ).items())),
        "n_point_predictions": len(points),
        "n_point_failures": len(failures),
        "point_output_coverage": _fraction(len(points), n),
        "success_counts": successes,
        "success_rates": {key: _fraction(value, n) for key, value in successes.items()},
        "conditional_3d_error_cm": _stats(errors_cm),
        "input_status_counts_all_rows": dict(sorted(Counter(row["input_status"] for row in rows).items())),
        "input_status_counts_gt_evaluable": dict(sorted(Counter(
            row["input_status"] for row in eligible
        ).items())),
        "point_output_failure_counts": dict(sorted(Counter(
            row["output_failure"] or "invalid_point_output" for row in failures
        ).items())),
        "point_failure_reason_counts": dict(sorted(Counter(
            row["failure_reason"] or "unspecified_failure" for row in failures
        ).items())),
        "n_angle_gt_evaluable": n_angles,
        "n_angle_gt_undefined": n - n_angles,
        "point_derived_angle_deg": {
            **_stats(point_angles),
            "coverage": _fraction(len(point_angles), n_angles),
            "n_missing_or_undefined": n_angles - len(point_angles),
        },
        "direct_direction_angle_deg": {
            **_stats(direct_angles),
            "coverage": _fraction(len(direct_angles), n_angles),
            "n_missing_or_undefined": n_angles - len(direct_angles),
        },
    }
    return result


def summarize(prediction_rows: Iterable[Row]) -> dict[str, Any]:
    """Summarize independent views, retaining every GT-evaluable input failure.

    Rates are fractions in [0,1]; empty-denominator rates and undefined
    conditional means are None, never fabricated as zero. Duplicate keys raise.
    No per-moment averages, point fusion, best-view/oracle selections or
    cross-seed combinations are performed.
    """
    rows = []
    seen = set()
    for raw in prediction_rows:
        row = _normalize_row(raw)
        if row["key"] in seen:
            raise ValueError(f"Duplicate view key: {row['key']}")
        seen.add(row["key"])
        rows.append(row)

    def groups(field: str) -> dict[str, Any]:
        buckets = defaultdict(list)
        for row in rows:
            buckets[row[field]].append(row)
        return {name: _group_summary(bucket) for name, bucket in sorted(buckets.items())}

    frame_groups = {name: [] for name in ("in_frame", "out_of_frame", "unknown")}
    for row in rows:
        frame_groups[row["in_frame"]].append(row)
    return {
        "schema_version": "gfie_mvgt_per_view_metrics_v1",
        "protocol": {
            "unit": "one synchronized sample x one camera",
            "point_denominator": "all rows with finite target_world_m, including input/output failures",
            "success_threshold_rule": "Euclidean error <= threshold; missing prediction is failure",
            "rates_unit": "fraction",
            "point_error_unit": "centimetres",
            "angle_unit": "degrees",
            "mean_error_population": "conditional on a valid prediction; always report coverage",
            "angle_reference_eye": "annotated GT eye, evaluation only",
            "point_derived_angle": "angle(predicted point - GT eye, GT point - GT eye)",
            "direct_direction_angle": "angle(network direction in world frame, GT point - GT eye)",
            "frame_groups": "fixed GT projection groups; unknown remains reported",
            "aggregation": "equal weight for each view; no per-sample averaging or oracle choice",
            "manifest_validation_required": True,
        },
        "overall": _group_summary(rows),
        "by_scene": groups("scene"),
        "by_camera": groups("camera_id"),
        "by_target_in_frame": {name: _group_summary(bucket) for name, bucket in frame_groups.items()},
    }


def self_test() -> dict[str, Any]:
    """Independent small examples guard the non-dropping evaluation contract."""
    def row(sample, camera, prediction, **extra):
        base = {
            "sample_id": sample, "camera_id": camera, "scene": "synthetic",
            "target_world_m": [1.0, 0.0, 0.0], "gt_eye_world_m": [0.0, 0.0, 0.0],
            "predicted_world_m": prediction, "direct_direction_world": [1.0, 0.0, 0.0],
            "input_status": "ok", "target_in_frame": True,
        }
        base.update(extra)
        return base

    baseline = [
        row("a", "cam1", [1.125, 0.0, 0.0]),
        row("b", "cam1", [3.0, 0.0, 0.0]),
    ]
    with_failure = [baseline[0], row("b", "cam1", None, input_status="invalid_depth")]
    a, b = summarize(baseline)["overall"], summarize(with_failure)["overall"]
    assert a["n_gt_evaluable"] == b["n_gt_evaluable"] == 2
    assert a["success_rates"]["25cm"] == b["success_rates"]["25cm"] == 0.5
    assert a["point_output_coverage"] == 1.0 and b["point_output_coverage"] == 0.5
    assert b["conditional_3d_error_cm"]["mean"] < a["conditional_3d_error_cm"]["mean"]
    assert b["point_failure_reason_counts"] == {"invalid_depth": 1}
    assert b["point_derived_angle_deg"]["count"] == 1
    assert b["direct_direction_angle_deg"]["count"] == 2
    validate_manifest_keys(with_failure, baseline)
    try:
        validate_manifest_keys(with_failure[:1], baseline)
    except ValueError:
        pass
    else:
        raise AssertionError("Dropped failed view must be rejected by manifest validation")

    # Three views from one moment and one view from another: 3/4, not 1/2.
    unequal = [
        row("a", "c1", [1.0, 0.0, 0.0]),
        row("a", "c2", [1.0, 0.0, 0.0]),
        row("a", "c3", [1.0, 0.0, 0.0]),
        row("b", "c1", None, input_status="missing_head", target_in_frame=False),
    ]
    c = summarize(unequal)
    assert c["overall"]["success_rates"]["50cm"] == 0.75
    assert c["by_target_in_frame"]["out_of_frame"]["n_gt_evaluable"] == 1
    assert c["by_target_in_frame"]["out_of_frame"]["success_rates"]["50cm"] == 0.0

    edge = summarize([
        row("a", "1", [1.25, 0.0, 0.0]),
        row("a", "2", [1.5, 0.0, 0.0], gt_eye_world_m=None),
        row("a", "3", [float("nan"), 0.0, 0.0], target_in_frame=None),
        row("a", "4", [0.0, 0.0, 0.0], direct_direction_world=[0.0, 0.0, 0.0]),
        row("a", "5", None, target_world_m=None),
    ])["overall"]
    assert edge["n_rows"] == 5 and edge["n_gt_evaluable"] == 4
    assert edge["success_rates"] == {"25cm": 0.25, "50cm": 0.5}
    assert edge["n_angle_gt_evaluable"] == 3
    assert edge["point_derived_angle_deg"]["count"] == 1
    assert edge["direct_direction_angle_deg"]["count"] == 2
    assert edge["point_output_failure_counts"] == {"nonfinite_or_malformed_prediction": 1}
    assert summarize([])["overall"]["success_rates"]["25cm"] is None
    assert angle_degrees([1, 0, 0], [0, 1, 0]) == 90.0
    assert angle_degrees([1, 0, 0], [-1, 0, 0]) == 180.0
    assert angle_degrees([0, 0, 0], [1, 0, 0]) is None
    for invalid in (
        [baseline[0], baseline[0]],
        [dict(baseline[0], gt_evaluable=False)],
    ):
        try:
            summarize(invalid)
        except ValueError:
            pass
        else:
            raise AssertionError("Duplicate or model-dependent GT exclusion accepted")
    return {
        "passed": True,
        "failure_example": {
            "fixed_denominator": b["n_gt_evaluable"],
            "success_rate_before": a["success_rates"]["25cm"],
            "success_rate_after_abstention": b["success_rates"]["25cm"],
            "coverage_before": a["point_output_coverage"],
            "coverage_after_abstention": b["point_output_coverage"],
            "conditional_mean_cm_before": a["conditional_3d_error_cm"]["mean"],
            "conditional_mean_cm_after": b["conditional_3d_error_cm"]["mean"],
        },
        "per_view_weighting_example": c["overall"]["success_rates"]["50cm"],
        "manifest_drop_rejected": True,
        "angle_and_threshold_boundaries_checked": True,
    }


if __name__ == "__main__":
    import argparse
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if not args.self_test:
        parser.error("Use --self-test, or import summarize and validate_manifest_keys")
    print(json.dumps(self_test(), indent=2, allow_nan=False))
