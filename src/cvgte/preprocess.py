"""Shared, label-free MVGT feature cache and separate canonical supervision.

All pretrained networks are frozen. Given head boxes are allowed; released eye
detections/3D eye/gaze targets never enter shared feature construction. The cheap
head-box eye approximation and deterministic queries are engineering departures.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import time
import traceback

import numpy as np
from .geometry import project, triangulate, directions_to_world, cone_rays, ray_frustum_interval, depth_alignment, scene_scale


def read_jsonl(path):
    with Path(path).open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_json_atomic(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2))
    os.replace(temporary, path)


def canonical_camera(view, size):
    K = np.asarray(view['K'], dtype=np.float64).copy()
    K[0] *= size / view['width']
    K[1] *= size / view['height']
    return K


def undistort_pixel(xy, view, Knew):
    import cv2
    dist = np.asarray(view['distortion'], dtype=np.float64)
    if not dist.size:
        dist = np.zeros(5)
    return cv2.undistortPoints(np.asarray(xy, np.float64).reshape(-1, 1, 2),
                               np.asarray(view['K'], np.float64), dist,
                               P=Knew).reshape(-1, 2)


def canonical_labels(records, evaluation, path, size=448):
    """Separate canonical 2D GT file; never passed to make_cache."""
    labels = {r['sample_id']: r for r in evaluation}
    with Path(path).open('w') as handle:
        for row in records:
            by_camera = {v['camera']: v for v in labels[row['sample_id']]['views']}
            uv, location, inside, inside_valid = [], [], [], []
            for view in row['views']:
                label = by_camera[view['camera']]
                pixel = label['gaze_xy_px']
                mapped = undistort_pixel([pixel], view, canonical_camera(view, size))[0] / size if pixel is not None else np.zeros(2)
                finite = np.isfinite(mapped).all()
                uv.append(mapped.tolist() if finite else [0., 0.])
                location.append(bool(label['distance_2d_valid'] and finite and (mapped >= 0).all() and (mapped <= 1).all()))
                inside.append(float(label['in_frame_label'] or False))
                inside_valid.append(label['in_frame_label'] is not None)
            handle.write(json.dumps({'sample_id': row['sample_id'], 'split': row['split'],
                                     'cameras': [v['camera'] for v in row['views']],
                                     'uv': uv, 'location_valid': location, 'inout': inside,
                                     'inout_valid': inside_valid, 'coordinate_plane': 'undistorted_normalized_edges'}) + '\n')


def bounded_queries(eye, direction, cameras, far_planes, config):
    """Far plane comes from estimated DA3 surface, never from gaze GT.

    Intersect the central gaze ray with finite camera pyramids then sample a
    fixed 5x5 angular grid over the common distance interval (paper-style).
    """
    intervals = []
    for camera, far in zip(cameras, far_planes):
        interval = ray_frustum_interval(eye, direction, camera['K'], camera['RT'], camera['width'], camera['height'])
        if interval is None or not np.isfinite(far) or far <= 0:
            continue
        lo, hi = interval
        RT = np.asarray(camera['RT'])
        z0, slope = (RT[:, :3] @ eye + RT[:, 3])[2], (RT[:, :3] @ direction)[2]
        # far - (z0 + slope*d) >= 0
        if abs(slope) < 1e-12:
            if z0 > far:
                continue
        elif slope > 0:
            hi = min(hi, (far - z0) / slope)
        else:
            lo = max(lo, (far - z0) / slope)
        if hi > lo:
            intervals.append((lo, hi))
    if not intervals:
        raise ValueError('central_ray_outside_estimated_finite_scene')
    lo = max(config['head_margin_m'], min(x[0] for x in intervals))
    hi = max(x[1] for x in intervals)
    if not np.isfinite(hi) or hi <= lo:
        raise ValueError('empty_or_unbounded_estimated_scene')
    rays = cone_rays(direction, config['rays_grid'], config['spread_degrees'])
    distances = np.linspace(lo, hi, config['points_per_ray'])
    return (eye[None, None] + rays[:, None] * distances[None, :, None]).reshape(-1, 3), [float(lo), float(hi)]


def sample_maps_torch(maps, uv):
    import torch
    from torch.nn import functional as F
    tensor = torch.as_tensor(maps) if not torch.is_tensor(maps) else maps
    grid = torch.as_tensor(2 * uv - 1, dtype=tensor.dtype, device=tensor.device)[:, None]
    return F.grid_sample(tensor, grid, align_corners=False).squeeze(2).transpose(1, 2)


def make_cache(row, networks, config):
    """Receives only input index row, with no annotation/evaluation dictionaries."""
    import cv2
    from PIL import Image
    import torch
    size = config['image_size'][0]
    views = row['views']
    if len(views) != 6 or [v['camera'] for v in views] != [f'Cam{i}' for i in range(1, 7)]:
        raise ValueError('requires_six_ordered_source_images')
    if not row['minimum_two_heads']:
        raise ValueError('fewer_than_two_head_boxes')
    cameras, scene_images, head_images, head_boxes, head_indices, eye_pixels = [], [], [], [], [], []
    gazelle_boxes = []
    head_available = np.array([v['head_bbox_xyxy'] is not None for v in views], dtype=bool)
    for i, view in enumerate(views):
        raw = cv2.imread(view['image'], cv2.IMREAD_COLOR)
        if raw is None:
            raise ValueError(f'unreadable_image:{view["image"]}')
        raw = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
        Korig = np.asarray(view['K'], np.float64)
        K = canonical_camera(view, size)
        dist = np.asarray(view['distortion'], np.float64)
        if not dist.size:
            dist = np.zeros(5)
        small = cv2.resize(raw, (size, size), interpolation=cv2.INTER_AREA)
        undistorted = cv2.undistort(small, K, dist, None, K)
        scene_images.append(Image.fromarray(undistorted))
        cameras.append({'K': K, 'RT': np.asarray(view['RT'], np.float64), 'width': size, 'height': size})
        box = view['head_bbox_xyxy']
        if box is None:
            gazelle_boxes.append(None)
            eye_pixels.append([np.nan, np.nan])
            continue
        x1, y1, x2, y2 = box
        corners = np.array([[x1, y1], [x2, y1], [x1, y2], [x2, y2]])
        unscaled_corners = undistort_pixel(corners, view, Korig)
        corrected_box = np.r_[unscaled_corners.min(0), unscaled_corners.max(0)]
        # Keep original resolution for GaT's head crop, not a ~15px thumbnail.
        full = cv2.undistort(raw, Korig, dist, None, Korig)
        head_images.append(Image.fromarray(full))
        head_boxes.append(corrected_box.tolist())
        head_indices.append(i)
        scaled_corners = undistort_pixel(corners, view, K)
        normalized_box = np.r_[scaled_corners.min(0), scaled_corners.max(0)] / size
        gazelle_boxes.append(np.clip(normalized_box, 0., 1.).tolist())
        fx, fy = config['eye_fallback']
        fallback = [[x1 + fx * (x2 - x1), y1 + fy * (y2 - y1)]]
        eye_pixels.append(undistort_pixel(fallback, view, K)[0])
    ids = head_indices
    eye, errors = triangulate([eye_pixels[i] for i in ids], [cameras[i]['K'] for i in ids], [cameras[i]['RT'] for i in ids])
    camera_directions = networks['gat'].infer(head_images, head_boxes).detach().cpu().numpy()
    direction = directions_to_world(camera_directions, [cameras[i]['RT'] for i in ids], np.diag(config['gat_opencv_basis']))
    RT = np.asarray([c['RT'] for c in cameras], np.float32)
    K = np.asarray([c['K'] for c in cameras], np.float32)
    extrinsics4 = np.tile(np.eye(4, dtype=np.float32), (6, 1, 1))
    extrinsics4[:, :3, :] = RT
    prediction = networks['da3'].infer([np.asarray(im) for im in scene_images], extrinsics4, K)
    depth = np.asarray(prediction.depth, np.float32)
    if depth.shape[0] != 6 or prediction.intrinsics is None:
        raise ValueError('DA3_missing_camera_depth_or_intrinsics')
    canonical_depth = []
    for i, values in enumerate(depth):
        # DA3 may crop/rescale: explicitly warp returned depth plane to canonical K.
        outK = np.asarray(prediction.intrinsics[i], np.float64)
        yy, xx = np.mgrid[:size, :size]
        p = np.stack([xx, yy, np.ones_like(xx)], -1) @ (outK @ np.linalg.inv(K[i])).T
        canonical_depth.append(cv2.remap(values, (p[..., 0] / p[..., 2]).astype(np.float32),
                                          (p[..., 1] / p[..., 2]).astype(np.float32), cv2.INTER_LINEAR,
                                          borderMode=cv2.BORDER_CONSTANT, borderValue=0))
    depth = np.asarray(canonical_depth, np.float32)
    eye_surface = []
    for i in range(6):
        pixel, z = project(eye, K[i], RT[i])
        x, y = np.round(pixel).astype(int)
        eye_surface.append(float(depth[i, y, x]) if head_available[i] and z > 0 and 0 <= x < size and 0 <= y < size else np.nan)
    depth_scale = depth_alignment(eye, cameras, eye_surface)
    depth *= depth_scale
    far_planes = np.array([np.percentile(d[np.isfinite(d) & (d > 0)], config['far_surface_percentile']) for d in depth], np.float32)
    query_config = dict(config)
    if config.get('head_margin_scene_fraction') is not None:
        query_config['head_margin_m'] = scene_scale(eye, RT) * config['head_margin_scene_fraction']
    points, interval = bounded_queries(eye, direction, cameras, far_planes, query_config)
    uv, z, visible = [], [], []
    for c in cameras:
        pixel, camera_z = project(points, c['K'], c['RT'])
        normalized = pixel / size
        uv.append(normalized)
        z.append(camera_z)
        visible.append((camera_z > 0) & np.isfinite(normalized).all(-1) & (normalized >= 0).all(-1) & (normalized <= 1).all(-1))
    uv, z, valid = np.asarray(uv, np.float32), np.asarray(z, np.float32), np.asarray(visible)
    gazelle, semantic = networks['gazelle'].infer(scene_images, gazelle_boxes)
    safe_uv = np.nan_to_num(uv, nan=-10., posinf=10., neginf=-10.)
    sampled_semantic = sample_maps_torch(semantic, safe_uv).to(torch.float16).cpu().numpy()
    sampled_depth = sample_maps_torch(torch.as_tensor(depth[:, None], device=semantic.device), safe_uv).squeeze(-1).cpu().numpy()
    valid &= np.isfinite(sampled_depth) & (sampled_depth > 0)
    if not valid.any():
        raise ValueError('no_valid_query_projection')
    scale = scene_scale(eye, RT)
    delta = np.where(valid, (sampled_depth - z) / scale, 0.).astype(np.float32)
    pseudo_uv, pseudo_inout = [], []
    for h, probability in zip(gazelle['heatmap'], gazelle['inout']):
        heat = h[0].detach().float().cpu().numpy()
        iy, ix = np.unravel_index(np.argmax(heat), heat.shape)
        pseudo_uv.append([(ix + .5) / heat.shape[1], (iy + .5) / heat.shape[0]])
        pseudo_inout.append(float(probability[0].detach().cpu()))
    pseudo_uv, pseudo_inout = np.asarray(pseudo_uv, np.float32), np.asarray(pseudo_inout, np.float32)
    pseudo_valid = head_available & (pseudo_inout >= config['pseudo_in_threshold'])
    # Direction filter is projected tangent agreement, not a GT-based selection.
    angular_errors = np.full(6, np.nan, np.float32)
    for i, c in enumerate(cameras):
        p0, z0 = project(eye, c['K'], c['RT'])
        p1, z1 = project(eye + .01 * scale * direction, c['K'], c['RT'])
        a, b = p1 - p0, pseudo_uv[i] * size - p0
        if z0 > 0 and z1 > 0 and np.linalg.norm(a) > 1e-6 and np.linalg.norm(b) > 1e-6:
            angle = np.rad2deg(np.arccos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)), -1., 1.)))
            angular_errors[i] = angle
            pseudo_valid[i] &= angle <= config['pseudo_direction_filter_degrees']
    return {'query_xyz_m': points.astype(np.float32), 'sampled_semantic': sampled_semantic,
            'sampled_depth_m': sampled_depth.astype(np.float32), 'uv': safe_uv, 'delta': delta,
            'valid': valid, 'K': K, 'RT': RT, 'image_hw': np.full((6, 2), size, np.float32),
            'scene_scale_m': np.float32(scale), 'eye_xyz_m': eye.astype(np.float32),
            'direction_world': direction.astype(np.float32), 'camera_directions_gat': camera_directions.astype(np.float32),
            'head_available': head_available, 'eye_reprojection_error_px': errors.astype(np.float32),
            'pseudo_uv': pseudo_uv, 'pseudo_location_valid': pseudo_valid,
            'pseudo_inout': pseudo_inout, 'pseudo_inout_valid': head_available,
            'pseudo_direction_error_deg': angular_errors, 'far_planes_m': far_planes,
            'distance_interval_m': np.asarray(interval, np.float32), 'depth_scale': np.float32(depth_scale)}


def process(records, output, project_root, config, limit_per_scene=None, limit_per_split=None):
    if config.get('cache_version') == 2:
        from .preprocess_v2 import process_v2
        return process_v2(records, output, project_root, config, limit_per_scene, limit_per_split)
    import torch
    from .adapters import OriginalGazelle, GaTDirection, MultiViewDepth
    output = Path(output); (output / 'cache').mkdir(parents=True, exist_ok=True)
    assets = json.loads((Path(project_root) / 'outputs/assets/manifest.json').read_text())
    provenance = {'version': 'mvgt-shared-cache-v1', 'configuration': config,
                  'asset_sha256': {k: v['sha256'] for k, v in assets['assets'].items()},
                  'input_gt_policy': 'head_bbox_only; no official eye2D/eye3D/gaze',
                  'distortion': 'cv2.undistort with same scaled K',
                  'query_sampling': 'fixed no jitter, finite DA3 surface far planes',
                  'coordinate_unit': config.get('coordinate_unit', 'metre'),
                  'source_sha256': {name: hashlib.sha256((Path(project_root) / 'src/cvgte' / name).read_bytes()).hexdigest()
                                    for name in ['preprocess.py', 'data.py', 'geometry.py', 'adapters.py']}}
    digest = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
    write_json_atomic(output / 'provenance.json', dict(provenance, provenance_sha256=digest))
    if not torch.cuda.is_available():
        raise RuntimeError('Shared preprocessing requires allocated CUDA GPU')
    torch.set_num_threads(config.get('cpu_threads', 6))
    networks = {'gazelle': OriginalGazelle(project_root), 'gat': GaTDirection(project_root), 'da3': MultiViewDepth(project_root)}
    counts, scene_counts = {'ready': 0, 'failed': 0, 'resumed': 0}, {}
    with (output / 'manifest.jsonl').open('w', buffering=1) as manifest, (output / 'failures.jsonl').open('w', buffering=1) as failures:
        for row in records:
            group = row['scene'] + ':' + row['split'] if limit_per_split is not None else row['scene']
            budget = limit_per_split if limit_per_split is not None else limit_per_scene
            if budget is not None and scene_counts.get(group, 0) >= budget:
                continue
            scene_counts[group] = scene_counts.get(group, 0) + 1
            name = row['sample_id'].replace('/', '__')
            cache_path = output / 'cache' / f'{name}.npz'
            started = time.time()
            try:
                ready = False
                if cache_path.exists():
                    with np.load(cache_path, allow_pickle=False) as cache:
                        ready = str(cache['provenance_sha256']) == digest and cache['query_xyz_m'].shape == (config['rays_grid'] ** 2 * config['points_per_ray'], 3)
                if ready:
                    counts['resumed'] += 1
                else:
                    value = make_cache(row, networks, config)
                    temporary = cache_path.with_name(cache_path.name + '.part')
                    with temporary.open('wb') as handle:
                        np.savez(handle, **value, provenance_sha256=np.asarray(digest))
                    os.replace(temporary, cache_path)
                with np.load(cache_path, allow_pickle=False) as cache:
                    details = {'pseudo_location_count': int(cache['pseudo_location_valid'].sum()),
                               'pseudo_inout_count': int(cache['pseudo_inout_valid'].sum()),
                               'estimated_eye_reprojection_mean_px': float(cache['eye_reprojection_error_px'].mean()),
                               'valid_query_count': int(cache['valid'].any(0).sum())}
                record = {k: row[k] for k in ['sample_id', 'scene', 'subject', 'split', 'views']}
                record.update(cache_path=str(cache_path), coordinate_unit=config.get('coordinate_unit', 'metre'),
                              units_verified=config.get('units_verified', True), cameras=[v['camera'] for v in row['views']],
                              provenance_sha256=digest, input_valid=True, **details)
                manifest.write(json.dumps(record) + '\n')
                counts['ready'] += 1
                print(json.dumps({'sample_id': row['sample_id'], 'seconds': round(time.time() - started, 2), **details, **counts}), flush=True)
            except Exception as error:
                failures.write(json.dumps({'sample_id': row['sample_id'], 'reason': str(error), 'error_type': type(error).__name__, 'traceback': traceback.format_exc()}) + '\n')
                counts['failed'] += 1
                print(json.dumps({'sample_id': row['sample_id'], 'failed_reason': str(error), **counts}), flush=True)
            write_json_atomic(output / 'progress.json', dict(counts, attempted_by_scene=scene_counts, last_sample_id=row['sample_id']))
    return counts
