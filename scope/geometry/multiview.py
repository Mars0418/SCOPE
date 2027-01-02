"""Cross-view surface support and ordered voxel merging for calibrated reconstructions."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np

_pool = ThreadPoolExecutor(max_workers=4)


def supported(points, valid, intrinsics, poses, tol=0.03):
    transforms = np.linalg.inv(poses)[:, :3]
    n, h, w = valid.shape
    keep = np.zeros_like(valid)

    def one(i):
        indices = np.flatnonzero(valid[i])
        world = points[i].reshape(-1, 3)[indices]
        pending = np.arange(len(indices))
        for j in range(n):
            if j == i or not pending.size:
                continue
            query = world[pending]
            transform = transforms[j]
            cam = query @ transform[:, :3].T + transform[:, 3]
            pixel = cam @ intrinsics[j].T
            z = cam[:, 2]
            with np.errstate(divide="ignore", invalid="ignore"):
                uv = pixel[:, :2] / pixel[:, 2:]
            q = np.flatnonzero(
                np.isfinite(uv).all(1)
                & (z > 0)
                & (uv[:, 0] >= 0)
                & (uv[:, 0] < w)
                & (uv[:, 1] >= 0)
                & (uv[:, 1] < h)
            )
            if not q.size:
                continue
            xy = np.rint(uv[q]).astype(int)
            x = xy[:, 0].clip(0, w - 1)
            y = xy[:, 1].clip(0, h - 1)
            good = valid[j, y, x]
            q = q[good]
            if not q.size:
                continue
            other = points[j, y[good], x[good]]
            other_cam = other @ transform[:, :3].T + transform[:, 3]
            scale = np.maximum(z[q], 1e-08)
            agree = (np.abs(other_cam[:, 2] - z[q]) / scale <= tol) & (
                np.linalg.norm(other - query[q], axis=-1) <= tol * scale
            )
            matched = q[agree]
            keep[i].reshape(-1)[indices[pending[matched]]] = True
            remaining = np.ones(len(pending), bool)
            remaining[matched] = False
            pending = pending[remaining]

    list(_pool.map(one, range(n)))
    return keep


def voxel_points(points, size):
    if not len(points):
        return points
    keys = np.floor(points / size).astype(np.int64)
    low, high = (keys.min(0), keys.max(0))
    spans = [int(hi) - int(lo) + 1 for lo, hi in zip(low, high)]
    if spans[0] * spans[1] * spans[2] >= 2**63:
        _, first = np.unique(keys, axis=0, return_index=True)
    else:
        shifted = keys - low
        packed = (shifted[:, 0] * spans[1] + shifted[:, 1]) * spans[2] + shifted[:, 2]
        _, first = np.unique(packed, return_index=True)
    return points[first]


def unproject_depth(depth, K, RT):
    depth = np.asarray(depth, np.float64)
    yy, xx = np.mgrid[: depth.shape[0], : depth.shape[1]]
    pixels = np.stack([xx, yy, np.ones_like(xx)], -1)
    camera = pixels @ np.linalg.inv(K).T * depth[..., None]
    return (camera - np.asarray(RT)[:, 3]) @ np.asarray(RT)[:, :3]


class AlignmentError(ValueError):
    """A camera alignment cannot be used to build a geometry cache."""


def align_camera_centers(predicted_poses, known_poses):
    """Similarity alignment using calibration only; never eye/gaze GT."""
    src = np.asarray(predicted_poses, np.float64)[:, :3, 3]
    dst = np.asarray(known_poses, np.float64)[:, :3, 3]
    a, b = (src - src.mean(0), dst - dst.mean(0))
    if np.linalg.matrix_rank(a) < 2 or np.linalg.matrix_rank(b) < 2:
        raise AlignmentError("degenerate_camera_center_alignment")
    U, s, Vt = np.linalg.svd(b.T @ a / len(a))
    correction = np.ones(3)
    correction[-1] = np.linalg.det(U @ Vt)
    rotation = U @ np.diag(correction) @ Vt
    scale = float((s * correction).sum() / (a * a).sum(axis=1).mean())
    if not np.isfinite(scale) or scale <= 0:
        raise AlignmentError("invalid_calibration_similarity_scale")
    translation = dst.mean(0) - scale * rotation @ src.mean(0)
    errors = np.linalg.norm(scale * (src @ rotation.T) + translation - dst, axis=1)
    baseline = np.sqrt((b * b).sum(axis=1).mean())
    pose_rot = rotation[None] @ np.asarray(predicted_poses)[:, :3, :3]
    relative = np.asarray(known_poses)[:, :3, :3].transpose(0, 2, 1) @ pose_rot
    angles = np.rad2deg(np.arccos(np.clip((np.trace(relative, axis1=1, axis2=2) - 1) / 2, -1, 1)))
    return (
        scale,
        rotation,
        translation,
        float(np.sqrt((errors * errors).mean()) / baseline),
        angles,
    )


def align_native(points, poses, known_poses):
    scale, rotation, translation, rms, angles = align_camera_centers(poses, known_poses)
    aligned = np.asarray(points, float) @ rotation.T * scale + translation
    return (
        aligned.astype(np.float32),
        dict(
            scale=float(scale),
            rotation=rotation.tolist(),
            translation=translation.tolist(),
            camera_center_relative_rms=float(rms),
            camera_rotation_error_degrees=angles.tolist(),
        ),
    )


def rasterize_depth(points, valid, K, poses, height, width):
    """Official camera-Z z-buffer; no depth hallucination or gaze input."""
    cloud = np.asarray(points)[np.asarray(valid) & np.isfinite(points).all(-1)]

    def process_view(i):
        rt = np.linalg.inv(poses[i])
        camera = cloud @ rt[:3, :3].T + rt[:3, 3]
        z = camera[:, 2]
        pixel = camera @ K[i].T
        with np.errstate(divide="ignore", invalid="ignore"):
            uv = pixel[:, :2] / pixel[:, 2:]
        m = (
            (z > 0)
            & np.isfinite(uv).all(1)
            & (uv[:, 0] >= 0)
            & (uv[:, 0] < width)
            & (uv[:, 1] >= 0)
            & (uv[:, 1] < height)
        )
        xy = np.floor(uv[m] + 0.5).astype(int)
        xy[:, 0] = np.clip(xy[:, 0], 0, width - 1)
        xy[:, 1] = np.clip(xy[:, 1], 0, height - 1)
        depth = np.full(height * width, np.inf, dtype=np.float32)
        np.minimum.at(depth, xy[:, 1] * width + xy[:, 0], z[m].astype(np.float32))
        return np.where(np.isfinite(depth), depth, 0).reshape(height, width)

    depth = np.stack(list(_pool.map(process_view, range(len(poses)))))
    return (depth, depth > 0)
