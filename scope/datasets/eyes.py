"""Label-free face-quality gate and timestamp-level eye triangulation fallback."""

import copy
import itertools

import numpy as np

from ..conditioning import undistort_pixel, unit


def frontal_quality(landmarks, box, config):
    p = np.asarray(landmarks, np.float64).reshape(5, 2)
    if not np.isfinite(p).all():
        return False, "nonfinite_landmarks"
    left, right, nose, m1, m2 = p
    midpoint = (left + right) / 2
    sep = float(np.linalg.norm(right - left))
    width = max(float(box[2] - box[0]), 1.0)
    if sep < config.get("min_eye_separation_px", 8.0) or sep / width < 0.15:
        return False, "eyes_too_small"
    horizontal = abs(float(nose[0] - midpoint[0])) / sep
    tilt = abs(float(right[1] - left[1])) / sep
    if horizontal > config.get("frontal_nose_offset_ratio", 0.35) or tilt > 0.45:
        return False, "nonfrontal_or_large_roll"
    if nose[1] <= midpoint[1] or ((m1 + m2) / 2)[1] <= nose[1]:
        return False, "invalid_facial_order"
    return True, "accepted"


def estimate_eye(detections, cameras, fallback_pixels, head_ids, config):
    ids = [i for i, d in enumerate(detections) if d.get("accepted")]
    limit = config.get("triangulation_reprojection_max_px", 3.0)
    best = None
    # Robust consensus from pair hypotheses; both eyes must pass in same views.
    for pair in itertools.combinations(ids, 2):
        try:
            hypotheses = []
            for eye_id in range(2):
                hypotheses.append(
                    triangulate(
                        [detections[i]["eyes"][eye_id] for i in pair],
                        [cameras[i]["K"] for i in pair],
                        [cameras[i]["RT"] for i in pair],
                    )[0]
                )
            midpoint = np.mean(hypotheses, 0)
            centers = [-cameras[i]["RT"][:, :3].T @ cameras[i]["RT"][:, 3] for i in pair]
            sine = np.linalg.norm(
                np.cross(unit(midpoint - centers[0]), unit(midpoint - centers[1]))
            )
            if sine < config.get("minimum_triangulation_angle_sine", 0.035):
                continue
            keep = []
            for i in ids:
                errors = []
                for side, point in enumerate(hypotheses):
                    uv, z = project(point, cameras[i]["K"], cameras[i]["RT"])
                    errors.append(
                        np.linalg.norm(uv - detections[i]["eyes"][side]) if z > 0 else np.inf
                    )
                if max(errors) <= limit:
                    keep.append(i)
            if len(keep) < 2:
                continue
            points, all_errors = [], []
            for side in range(2):
                point, errors = triangulate(
                    [detections[i]["eyes"][side] for i in keep],
                    [cameras[i]["K"] for i in keep],
                    [cameras[i]["RT"] for i in keep],
                )
                points.append(point)
                all_errors.append(errors)
            if np.max(all_errors) > limit:
                continue
            # Reject coincident eye estimates.
            if np.linalg.norm(points[0] - points[1]) < 1e-8:
                continue
            score = (len(keep), -float(np.mean(all_errors)))
            if best is None or score > best[0]:
                best = (score, points, all_errors, keep)
        except ValueError:
            continue
    if best is not None:
        _, points, errors, keep = best
        return (
            np.mean(points, 0),
            np.asarray(errors).mean(0),
            {
                "method": "retinaface_two_eye_triangulation",
                "reliable_face_views": ids,
                "triangulation_views": keep,
                "fallback_reason": None,
                "left_right_xyz": np.asarray(points).tolist(),
            },
        )
    reason = (
        "fewer_than_two_reliable_frontal_faces" if len(ids) < 2 else "triangulation_quality_failed"
    )
    eye, errors = triangulate(
        [fallback_pixels[i] for i in head_ids],
        [cameras[i]["K"] for i in head_ids],
        [cameras[i]["RT"] for i in head_ids],
    )
    return (
        eye,
        errors,
        {
            "method": "head_box_fallback",
            "reliable_face_views": ids,
            "triangulation_views": head_ids,
            "fallback_reason": reason,
            "left_right_xyz": None,
        },
    )


def project(points, K, RT):
    points, K, RT = map(lambda x: np.asarray(x, dtype=np.float64), (points, K, RT))
    camera = points @ RT[:, :3].T + RT[:, 3]
    homogeneous = camera @ K.T
    z = camera[..., 2]
    safe = np.where(np.abs(homogeneous[..., 2]) > 1e-10, homogeneous[..., 2], np.nan)
    return homogeneous[..., :2] / safe[..., None], z


def triangulate(pixels, Ks, RTs):
    """DLT; caller must undistort pixels. Reject behind-camera solutions."""
    if len(pixels) < 2:
        raise ValueError("At least two eye detections are required")
    if len(pixels) != len(Ks) or len(pixels) != len(RTs):
        raise ValueError("Eye pixel and camera counts differ")
    rows = []
    for (u, v), K, RT in zip(pixels, Ks, RTs):
        P = np.asarray(K) @ np.asarray(RT)
        rows.extend([u * P[2] - P[0], v * P[2] - P[1]])
    A = np.asarray(rows)
    if np.linalg.matrix_rank(A) < 3:
        raise ValueError("Degenerate triangulation")
    _, _, vh = np.linalg.svd(A)
    h = vh[-1]
    if abs(h[3]) < 1e-10:
        raise ValueError("Triangulated eye lies at infinity")
    X = h[:3] / h[3]
    errors = []
    for xy, K, RT in zip(pixels, Ks, RTs):
        uv, z = project(X, K, RT)
        if z <= 0 or not np.all(np.isfinite(uv)):
            raise ValueError("Triangulated eye is behind an input camera")
        errors.append(np.linalg.norm(uv - xy))
    return X, np.asarray(errors)


class RetinaFaceEyes:
    def __init__(self, root, device="cuda"):
        import torch
        from facexlib.detection.retinaface import RetinaFace

        self.model = RetinaFace(network_name="resnet50", half=False, device=torch.device(device))
        state = torch.load(root, map_location="cpu", weights_only=True)
        state = {k.removeprefix("module."): v for k, v in state.items()}
        self.model.load_state_dict(state, strict=True)
        self.model.requires_grad_(False).eval()

    def infer(self, full_rgb, head_box, config):
        import cv2
        import torch
        from PIL import Image

        h, w = full_rgb.shape[:2]
        x1, y1, x2, y2 = np.asarray(head_box, float)
        pad = 0.25 * max(x2 - x1, y2 - y1)
        x0, y0 = max(int(x1 - pad), 0), max(int(y1 - pad), 0)
        xa, ya = min(int(x2 + pad) + 1, w), min(int(y2 + pad) + 1, h)
        crop = full_rgb[y0:ya, x0:xa]
        if crop.size == 0:
            return {"accepted": False, "reason": "empty_head_crop"}
        factor = 512.0 / max(crop.shape[:2])
        crop = cv2.resize(crop, None, fx=factor, fy=factor, interpolation=cv2.INTER_LINEAR)
        with torch.inference_mode():
            faces = self.model.detect_faces(
                Image.fromarray(crop),
                conf_threshold=config.get("confidence_threshold", 0.9),
                use_origin_size=True,
            )
        candidates = []
        for row in faces:
            box = row[:4] / factor + np.array([x0, y0, x0, y0])
            p = row[5:].reshape(5, 2) / factor + np.array([x0, y0])
            center = p[:2].mean(0)
            if not (x1 <= center[0] <= x2 and y1 <= center[1] <= y2):
                continue
            inter = np.maximum(
                np.minimum(box[2:], head_box[2:]) - np.maximum(box[:2], head_box[:2]), 0
            ).prod()
            area = np.maximum(box[2:] - box[:2], 0).prod()
            head_area = (x2 - x1) * (y2 - y1)
            iou = float(inter / max(area + head_area - inter, 1))
            candidates.append((iou, float(row[4]), p, box))
        if not candidates:
            return {"accepted": False, "reason": "no_face_associated_with_head"}
        _, score, p, box = max(candidates, key=lambda x: (x[0], x[1]))
        accepted, reason = frontal_quality(p, box, config)
        return {
            "accepted": accepted,
            "reason": reason,
            "confidence": score,
            "landmarks_full_undistorted": p.tolist(),
            "face_box": box.tolist(),
        }


def relaxed_eye(row, cached, config):
    import json

    detail = json.loads(str(cached["eye_details_json"]))
    detections = copy.deepcopy(detail["detections"])
    cameras = [{"K": cached["K"][i], "RT": cached["RT"][i]} for i in range(6)]
    fallback = []
    head_ids = []
    for i, view in enumerate(row["views"]):
        box = view["head_bbox_xyxy"]
        if box is None:
            fallback.append([np.nan, np.nan])
            detections[i] = {"accepted": False, "reason": "no_head_box"}
            continue
        head_ids.append(i)
        x1, y1, x2, y2 = box
        fallback.append(
            undistort_pixel([[x1 + 0.5 * (x2 - x1), y1 + 0.4 * (y2 - y1)]], view, cached["K"][i])[0]
        )
        d = detections[i]
        d["strict_accepted"] = bool(d.get("accepted"))
        landmarks = d.get("landmarks_full_undistorted")
        reason = None
        if landmarks is None:
            reason = d.get("reason", "no_cached_landmarks")
        else:
            p = np.asarray(landmarks, float)
            if p.shape != (5, 2) or not np.isfinite(p).all():
                reason = "nonfinite_landmarks"
            elif float(d.get("confidence", 0)) < 0.9:
                reason = "low_detector_confidence"
            elif np.linalg.norm(p[1] - p[0]) < 8:
                reason = "eyes_too_small"
            else:
                d["eyes"] = (p[:2] * [448 / view["width"], 448 / view["height"]]).tolist()
        d["accepted"] = reason is None
        d["reason"] = reason or "accepted_geometry_candidate"
    eye, errors, info = estimate_eye(detections, cameras, fallback, head_ids, config)
    if info["method"] == "retinaface_two_eye_triangulation":
        both = np.asarray(info["left_right_xyz"])
        behind = any(
            project(point, cameras[i]["K"], cameras[i]["RT"])[1] <= 0
            for point in both
            for i in info["triangulation_views"]
        )
        if behind:
            eye, errors = triangulate(
                [fallback[i] for i in head_ids],
                [cameras[i]["K"] for i in head_ids],
                [cameras[i]["RT"] for i in head_ids],
            )
            info.update(
                method="head_box_fallback",
                fallback_reason="refitted_eyes_behind_camera",
                triangulation_views=head_ids,
                left_right_xyz=None,
            )
    if info.get("fallback_reason") == "fewer_than_two_reliable_frontal_faces":
        info["fallback_reason"] = "fewer_than_two_geometry_candidate_faces"
    inliers = (
        info["triangulation_views"] if info["method"] == "retinaface_two_eye_triangulation" else []
    )
    for i, d in enumerate(detections):
        d["accepted_by_geometry"] = i in inliers
        if d.get("accepted") and i not in inliers:
            d["geometry_reason"] = "no_consensus_or_triangulation_failed"
    info.update(
        detections=detections,
        eye_reprojection_error_px=np.asarray(errors).tolist(),
        detection_candidate_count=sum(bool(d.get("accepted")) for d in detections),
        geometry_inlier_count=len(inliers),
        policy="confidence0.9, head association, finite landmarks, eye separation8px; geometry3px and sine0.035",
    )
    if not np.isfinite(eye).all():
        raise ValueError("nonfinite_relaxed_eye")
    return np.asarray(eye, np.float32), info
