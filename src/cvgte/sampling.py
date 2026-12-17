"""Deterministic paired ray-distance jitter and eye-centred P95 scene bounds."""
import hashlib
import numpy as np

def radial_interval(eye, world_points, valid, minimum, percentile=95.):
    points = np.asarray(world_points, np.float64)
    mask = np.asarray(valid, bool) & np.isfinite(points).all(-1)
    distances = np.linalg.norm(points[mask] - np.asarray(eye), axis=-1)
    distances = distances[np.isfinite(distances) & (distances > 0)]
    if not len(distances):
        raise ValueError('no_valid_world_surface_for_radial_p95')
    maximum = float(np.percentile(distances, percentile))
    if not np.isfinite(minimum) or minimum < 0 or maximum <= minimum:
        raise ValueError('empty_eye_centred_radial_interval')
    return np.array([minimum, maximum], np.float32)

def paired_seed(sample_id, epoch, seed=42):
    value = f'{seed}:{epoch}:{sample_id}'.encode()
    return int.from_bytes(hashlib.sha256(value).digest()[:8], 'little')

def generate_queries(arrays, sample_id, epoch=0, seed=42, jitter=False):
    eye = np.asarray(arrays['eye_xyz_m'], np.float64)
    rays = np.asarray(arrays['rays_world'], np.float64)
    lo, hi = np.asarray(arrays['distance_interval_m'], np.float64)
    bins = int(arrays['points_per_ray'])
    if bins < 2 or hi <= lo:
        raise ValueError('invalid_dynamic_sampling_interval')
    # Independent distance perturbations for every ray/bin, not angular jitter.
    distances = np.broadcast_to(np.linspace(lo, hi, bins), (len(rays), bins)).copy()
    if jitter:
        rng = np.random.default_rng(paired_seed(sample_id, epoch, seed))
        distances += rng.uniform(-.5, .5, distances.shape) * (hi-lo)/(bins-1)
        distances = np.clip(distances, lo, hi)
    return (eye[None,None] + rays[:,None] * distances[...,None]).reshape(-1,3).astype(np.float32)

def unproject_depth(depth, K, RT):
    depth = np.asarray(depth, np.float64)
    yy, xx = np.mgrid[:depth.shape[0], :depth.shape[1]]
    pixels = np.stack([xx, yy, np.ones_like(xx)], -1)
    camera = (pixels @ np.linalg.inv(K).T) * depth[...,None]
    return (camera - np.asarray(RT)[:,3]) @ np.asarray(RT)[:,:3]

def align_camera_centers(predicted_poses, known_poses):
    """Similarity alignment using calibration only; never eye/gaze GT."""
    src = np.asarray(predicted_poses, np.float64)[:,:3,3]
    dst = np.asarray(known_poses, np.float64)[:,:3,3]
    a, b = src-src.mean(0), dst-dst.mean(0)
    if np.linalg.matrix_rank(a) < 2 or np.linalg.matrix_rank(b) < 2:
        raise ValueError('degenerate_camera_center_alignment')
    U,s,Vt = np.linalg.svd(b.T @ a / len(a))
    correction = np.ones(3); correction[-1] = np.linalg.det(U @ Vt)
    rotation = U @ np.diag(correction) @ Vt
    scale = float((s * correction).sum() / (a*a).sum(axis=1).mean())
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('invalid_calibration_similarity_scale')
    translation = dst.mean(0) - scale * rotation @ src.mean(0)
    errors = np.linalg.norm(scale*(src@rotation.T)+translation-dst, axis=1)
    baseline = np.sqrt((b*b).sum(axis=1).mean())
    pose_rot = rotation[None] @ np.asarray(predicted_poses)[:,:3,:3]
    relative = np.asarray(known_poses)[:,:3,:3].transpose(0,2,1) @ pose_rot
    angles = np.rad2deg(np.arccos(np.clip((np.trace(relative,axis1=1,axis2=2)-1)/2,-1,1)))
    return scale, rotation, translation, float(np.sqrt((errors*errors).mean())/baseline), angles
