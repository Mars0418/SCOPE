"""Input-only metric geometry for the device-eye Self-MVGTE adaptation.

The RGB calibration is preserved, including its small nonorthogonality. Every
camera-to-master operation uses a true inverse. No gaze labels are read here.
"""
import numpy as np


def unit(x):
    a = np.asarray(x, np.float64)
    norm = np.linalg.norm(a, axis=-1, keepdims=True)
    if not np.isfinite(a).all() or np.any(norm < 1e-10):
        raise ValueError("nonfinite_or_zero_direction")
    return a / norm


def project(points, K, RT):
    camera = np.asarray(points) @ np.asarray(RT)[:, :3].T + np.asarray(RT)[:, 3]
    h = camera @ np.asarray(K).T
    z = camera[..., 2]
    divisor = np.where(np.abs(h[..., 2]) < 1e-12, np.nan, h[..., 2])
    return h[..., :2] / divisor[..., None], z


def world_directions(camera_directions, RT):
    # Baseline axis convention and equal normalized mean. No look-at/W1 term.
    converted = unit(camera_directions) * np.array([-1., -1., 1.])
    individual = unit(np.einsum("cij,cj->ci", np.linalg.inv(np.asarray(RT)[:, :, :3]), converted))
    return unit(individual.mean(0)), individual


def scale_from_eye(eye, RT):
    rt = np.asarray(RT, np.float64)
    centers = -np.einsum("cij,cj->ci", np.linalg.inv(rt[:, :, :3]), rt[:, :, 3])
    scale = float(np.linalg.norm(centers - np.asarray(eye), axis=-1).mean())
    if not np.isfinite(scale) or scale <= 1e-8:
        raise ValueError("degenerate_scene_scale")
    return scale


def cone_rays(direction):
    direction = unit(direction)
    ref = np.array([0., 1., 0.])
    if abs(direction @ ref) > .99:
        ref = np.array([1., 0., 0.])
    right = unit(np.cross(direction, ref))
    up = unit(np.cross(right, direction))
    offsets = np.linspace(-np.tan(np.deg2rad(12)), np.tan(np.deg2rad(12)), 5)
    return unit([direction + a*right + b*up for a in offsets for b in offsets]).astype(np.float32)


def ray_frustum_interval(eye, direction, K, RT, size=448):
    P = np.asarray(K) @ np.asarray(RT)
    a, b = P[:, :3] @ direction, P @ np.r_[eye, 1.]
    inequalities = [(a[2], b[2] - 1e-8), (a[0], b[0]),
                    (size*a[2]-a[0], size*b[2]-b[0]),
                    (a[1], b[1]), (size*a[2]-a[1], size*b[2]-b[1])]
    lo, hi = 0., np.inf
    for slope, intercept in inequalities:
        if abs(slope) < 1e-12:
            if intercept < 0:
                return None
        elif slope > 0:
            lo = max(lo, -intercept/slope)
        else:
            hi = min(hi, -intercept/slope)
    return (lo, hi) if hi > lo else None


def finite_interval(eye, direction, K, RT, depth):
    """Frozen LOSO finite-range rule, with exact inverse back-projection."""
    intervals = [ray_frustum_interval(eye, direction, k, rt) for k, rt in zip(K, RT)]
    intervals = [x for x in intervals if x is not None]
    if not intervals:
        raise ValueError("central_ray_outside_all_camera_frusta")
    lo, strict_hi = max(.15, min(x[0] for x in intervals)), max(x[1] for x in intervals)
    yy, xx = np.mgrid[0:448:8, 0:448:8]
    pixels = np.stack([xx, yy, np.ones_like(xx)], -1)
    distances = []
    for d, k, rt in zip(depth, K, RT):
        d = d[::8, ::8].astype(np.float64)
        valid = np.isfinite(d) & (d > 0)
        camera = (pixels @ np.linalg.inv(k).T) * d[..., None]
        world = (camera - rt[:, 3]) @ np.linalg.inv(rt[:, :3]).T
        distances.extend(np.linalg.norm(world[valid] - eye, axis=-1).tolist())
    if not distances:
        raise ValueError("no_DA3_surface_for_finite_extent")
    cap = float(np.percentile(distances, 99))
    hi = min(strict_hi, cap)
    if not np.isfinite(hi) or hi <= lo:
        raise ValueError("empty_finite_metric_interval")
    return np.asarray([lo, hi], np.float32), dict(strict_upper_unbounded=not np.isfinite(strict_hi),
        strict_upper_m=float(strict_hi) if np.isfinite(strict_hi) else None,
        upper_m=float(hi), cap_m=cap, lower_m=float(lo))


def reference_support(eye, rays, interval, K, RT, depth):
    """Independent bilinear depth support at uniform validation/test points."""
    points = (eye[None, None] + rays[:, None] * np.linspace(*interval, 48)[None, :, None]).reshape(-1, 3)
    mask = []
    for k, rt, dep in zip(K, RT, depth):
        pixels, z = project(points, k, rt)
        uv = pixels/448.
        finite = np.isfinite(uv).all(-1)
        valid = finite & (z > 0) & (uv >= 0).all(-1) & (uv <= 1).all(-1)
        xy = np.nan_to_num(pixels, nan=-100., posinf=-100., neginf=-100.) - .5
        xy = np.clip(xy, -100000., 100000.)
        x0, y0 = np.floor(xy).astype(np.int64).T
        surface = np.zeros(len(points), np.float64)
        for dx, dy in [(0, 0), (0, 1), (1, 0), (1, 1)]:
            x, y = x0+dx, y0+dy
            inside = (x >= 0) & (x < 448) & (y >= 0) & (y < 448)
            weight = (1-np.abs(xy[:, 0]-x))*(1-np.abs(xy[:, 1]-y))
            surface += dep[np.clip(y, 0, 447), np.clip(x, 0, 447)]*weight*inside
        mask.append(valid & np.isfinite(surface) & (surface > 0))
    return np.asarray(mask, bool)


def pseudo_filter(eye, direction, scale, K, RT, uv, inout, head_available):
    valid = np.asarray(head_available, bool) & (np.asarray(inout) >= .5)
    angles = np.full(len(K), np.nan, np.float32)
    for i, (k, rt) in enumerate(zip(K, RT)):
        if not head_available[i]:
            continue
        p0, z0 = project(eye, k, rt)
        p1, z1 = project(eye+.01*scale*direction, k, rt)
        a, b = p1-p0, uv[i]*448-p0
        if z0 <= 0 or z1 <= 0 or not np.isfinite(a).all() or not np.isfinite(b).all() or min(np.linalg.norm(a), np.linalg.norm(b)) < 1e-8:
            valid[i] = False
            continue
        angles[i] = np.degrees(np.arccos(np.clip(a@b/(np.linalg.norm(a)*np.linalg.norm(b)), -1., 1.)))
        valid[i] &= angles[i] <= 30.
    return valid, angles
