"""Geometry in metres with OpenCV world-to-camera [R|t] and undistorted pixels."""
from __future__ import annotations

import numpy as np


def unit(v):
    v = np.asarray(v, dtype=np.float64)
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    if not np.all(np.isfinite(v)) or np.any(norm < 1e-10):
        raise ValueError("Nonfinite or zero direction vector")
    return v / norm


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


def directions_to_world(camera_directions, RTs, basis=None):
    """Directions rotate only; translations must never be applied to vectors."""
    basis = np.eye(3) if basis is None else np.asarray(basis)
    if len(camera_directions) != len(RTs):
        raise ValueError("Gaze direction and camera counts differ")
    values = [np.asarray(RT)[:, :3].T @ basis @ unit(v)
              for v, RT in zip(camera_directions, RTs)]
    if not values:
        raise ValueError("No usable gaze directions")
    return unit(np.mean(unit(values), axis=0))


def cone_rays(direction, grid=5, degrees=12):
    v = unit(direction)
    ref = np.array([0., 1., 0.])
    if abs(v @ ref) > .99:
        ref = np.array([1., 0., 0.])
    right = unit(np.cross(v, ref))
    up = unit(np.cross(right, v))
    offsets = np.linspace(-np.tan(np.deg2rad(degrees)), np.tan(np.deg2rad(degrees)), grid)
    return unit(np.array([v + a * right + b * up for a in offsets for b in offsets]))


def ray_frustum_interval(eye, direction, K, RT, width, height):
    """Solve a*d+b >= 0 for five homogeneous frustum inequalities."""
    P = np.asarray(K) @ np.asarray(RT)
    a, b = P[:, :3] @ direction, P @ np.r_[eye, 1.]
    inequalities = [(a[2], b[2] - 1e-8), (a[0], b[0]),
                    (width * a[2] - a[0], width * b[2] - b[0]),
                    (a[1], b[1]), (height * a[2] - a[1], height * b[2] - b[1])]
    lo, hi = 0., np.inf
    for slope, intercept in inequalities:
        if abs(slope) < 1e-12:
            if intercept < 0:
                return None
        elif slope > 0:
            lo = max(lo, -intercept / slope)
        else:
            hi = min(hi, -intercept / slope)
    return (lo, hi) if hi > lo else None


def query_points(eye, direction, cameras, grid=5, bins=48, degrees=12,
                 head_margin=.15, maximum=None, rng=None):
    intervals = [ray_frustum_interval(eye, direction, c['K'], c['RT'], c['width'], c['height'])
                 for c in cameras]
    intervals = [x for x in intervals if x is not None]
    if not intervals:
        raise ValueError("Central gaze ray does not intersect any camera frustum")
    lo = max(head_margin, min(x[0] for x in intervals))
    hi = max(x[1] for x in intervals)
    if maximum is not None:
        hi = min(hi, maximum)
    if not np.isfinite(hi):
        raise ValueError("Unbounded frustum union; record a validated scene bound before sampling")
    if hi <= lo:
        raise ValueError("Empty metric search interval")
    distance = np.linspace(lo, hi, bins)
    if rng is not None:
        distance += rng.uniform(-.5, .5, bins) * (hi - lo) / (bins - 1)
        distance = np.clip(distance, lo, hi)
    rays = cone_rays(direction, grid, degrees)
    return (np.asarray(eye)[None, None] + rays[:, None] * distance[None, :, None]).reshape(-1, 3), (lo, hi)


def depth_alignment(eye, cameras, eye_surface_depths):
    if len(cameras) != len(eye_surface_depths):
        raise ValueError("Depth and camera counts differ")
    ratios = []
    for c, depth in zip(cameras, eye_surface_depths):
        z = (np.asarray(c['RT'])[:, :3] @ eye + np.asarray(c['RT'])[:, 3])[2]
        if z > 0 and np.isfinite(depth) and depth > 0:
            ratios.append(z / depth)
    if not ratios:
        raise ValueError("No valid predicted eye-surface depth for scale alignment")
    return float(np.median(ratios))


def scene_scale(eye, RTs):
    centers = [-np.asarray(RT)[:, :3].T @ np.asarray(RT)[:, 3] for RT in RTs]
    scale = float(np.mean(np.linalg.norm(np.asarray(centers) - eye, axis=1)))
    if not np.isfinite(scale) or scale < 1e-8:
        raise ValueError("Degenerate scene scale")
    return scale
