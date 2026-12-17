"""Kitchen evaluation and static six-view comparison; GT is read only here."""
import html
import json
from pathlib import Path
import numpy as np
import torch

from .model import RayMarchingDecoder
from .training import CachedDataset, atomic_json, load_cache, read_jsonl, seed_everything


def average_precision(labels, scores):
    labels, scores = np.asarray(labels, bool), np.asarray(scores, float)
    if not len(labels) or not labels.any():
        return None
    order = np.argsort(-scores, kind='stable')
    labels, scores = labels[order], scores[order]
    thresholds = np.r_[np.where(np.diff(scores) != 0)[0], len(scores) - 1]
    tp = np.cumsum(labels)[thresholds]
    recall = tp / labels.sum()
    precision = tp / (thresholds + 1)
    return float(np.sum(np.diff(np.r_[0., recall]) * precision))


def summary(values):
    return {'n': len(values), 'mean': float(np.mean(values)) if values else None,
            'median': float(np.median(values)) if values else None,
            'p95': float(np.percentile(values, 95)) if values else None}


def valid_point(label):
    point = label.get('xyz_m')
    if label.get('valid') and point is not None:
        value = np.asarray(point, float)
        if value.shape == (3,) and np.isfinite(value).all():
            return value
    return None


def metrics_for(records, unit):
    distance2d, distance3d, angles, in_labels, in_scores = [], [], [], [], []
    head_visible = []
    for record in records:
        if record.get('distance_3d') is not None:
            distance3d.append(record['distance_3d'])
        if record.get('angle_degrees') is not None:
            angles.append(record['angle_degrees'])
        for view in record['views']:
            if view['distance_2d'] is not None:
                distance2d.append(view['distance_2d'])
                if view['head_visible']:
                    head_visible.append(view['distance_2d'])
            if view['inout_valid']:
                in_labels.append(view['inout_gt'] >= .5)
                in_scores.append(view['inout_probability'])
    distance = summary(distance3d)
    distance['unit'] = unit
    return {'predicted_samples': len(records), 'distance_2d_normalized': summary(distance2d),
            'distance_2d_head_visible': summary(head_visible), 'distance_3d': distance,
            'angle_degrees_using_evaluation_gt_eye': summary(angles),
            'inout_ap': average_precision(in_labels, in_scores), 'inout_valid_views': len(in_labels),
            'inout_positive_views': int(sum(in_labels)), 'inout_negative_views': int(len(in_labels) - sum(in_labels)),
            'ap_note': 'ties aggregated by score threshold; undefined if no positives'}


def evaluate_comparison(manifest_path, labels2d_path, evaluation_labels_path,
                        pseudo_checkpoint, gt_checkpoint, output, device='cuda'):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    seed_everything(42)
    records = [r for r in read_jsonl(manifest_path) if r['split'] == 'test']
    labels2d = {r['sample_id']: r for r in read_jsonl(labels2d_path) if r['split'] == 'test'}
    labels3d = {r['sample_id']: r for r in read_jsonl(evaluation_labels_path)}
    dataset = CachedDataset(records, 'none')
    models, checkpoints = {}, {}
    for source, path in [('pseudo', pseudo_checkpoint), ('gt', gt_checkpoint)]:
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        model = RayMarchingDecoder(**checkpoint['model_arguments']).to(device)
        model.load_state_dict(checkpoint['state_dict'])
        model.eval()
        models[source], checkpoints[source] = model, checkpoint
    for key in ['initial_state_sha256', 'paired_manifest_sha256', 'seed']:
        if checkpoints['pseudo'][key] != checkpoints['gt'][key]:
            raise RuntimeError('Comparison checkpoints disagree on ' + key)
    unit = checkpoints['pseudo'].get('coordinate_unit', 'raw_calibration_unit')
    predictions = {source: [] for source in models}
    failures = []
    with torch.no_grad():
        for offset in range(0, len(records), 8):
            indices = list(range(offset, min(offset + 8, len(records))))
            try:
                inputs, _, ids = dataset.batch(indices, device)
                results = {source: model(inputs) for source, model in models.items()}
                for source, result in results.items():
                    if not torch.isfinite(result['gaze_xyz_m']).all() or not torch.isfinite(result['inout_probability']).all():
                        raise ValueError('Nonfinite evaluation prediction: ' + source)
            except (ValueError, RuntimeError) as exc:
                failures.extend({'sample_id': records[i]['sample_id'], 'reason': str(exc)} for i in indices)
                continue
            for batch_index, index in enumerate(indices):
                sample = records[index]
                sid = sample['sample_id']
                gt2, gt3 = labels2d[sid], labels3d.get(sid, {})
                target = valid_point(gt3.get('target_3d', {}))
                eye_gt = valid_point(gt3.get('eye_3d', {}))
                cached = load_cache(sample['cache_path'])
                for source, result in results.items():
                    xyz = result['gaze_xyz_m'][batch_index].cpu().numpy()
                    uv = result['reprojected_uv'][batch_index].cpu().numpy()
                    probabilities = result['inout_probability'][batch_index].cpu().numpy()
                    distance = float(np.linalg.norm(xyz - target)) if target is not None else None
                    angle = None
                    if target is not None and eye_gt is not None:
                        a, b = xyz - eye_gt, target - eye_gt
                        if np.linalg.norm(a) > 1e-10 and np.linalg.norm(b) > 1e-10:
                            angle = float(np.rad2deg(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1))))
                    views = []
                    original_views = {v['camera']: v for v in sample['views']}
                    for c, name in enumerate(gt2['cameras']):
                        location_valid = bool(gt2['location_valid'][c])
                        target_uv = np.asarray(gt2['uv'][c], float)
                        camera_rt = inputs['RT'][batch_index, c].cpu().numpy()
                        camera_z = float(camera_rt[2, :3] @ xyz + camera_rt[2, 3])
                        projected_finite = bool(np.isfinite(uv[c]).all())
                        views.append({'camera': name, 'predicted_uv': uv[c].tolist(),
                            'predicted_camera_z': camera_z, 'predicted_in_front': camera_z > 0,
                            'projected_finite': projected_finite,
                            'gt_uv': target_uv.tolist() if location_valid else None, 'distance_2d_valid': location_valid,
                            'distance_2d': float(np.linalg.norm(uv[c] - target_uv)) if location_valid else None,
                            'inout_probability': float(probabilities[c]), 'inout_gt': float(gt2['inout'][c]),
                            'inout_valid': bool(gt2['inout_valid'][c]),
                            'head_visible': original_views.get(name, {}).get('head_bbox_xyxy') is not None})
                    predictions[source].append({'sample_id': sid, 'scene': sample['scene'], 'source': source,
                        'gaze_xyz': xyz.tolist(), 'coordinate_unit': unit, 'estimated_eye_xyz': cached['eye_xyz_m'].tolist(),
                        'target_gt_xyz': target.tolist() if target is not None else None,
                        'target_gt_valid': target is not None, 'distance_3d': distance, 'angle_degrees': angle, 'views': views})
    for source, values in predictions.items():
        with (output / ('predictions_' + source + '.jsonl')).open('w') as fp:
            for value in values:
                fp.write(json.dumps(value, allow_nan=False) + '\n')
    metrics = {'test_scene': 'Kitchen', 'test_input_samples': len(records), 'prediction_failures': failures,
        'coordinate_unit': unit, 'gt_reprojection_validity_threshold_px': 35,
        'pseudo': metrics_for(predictions['pseudo'], unit), 'gt_2d_supervised': metrics_for(predictions['gt'], unit),
        'training': {source: {key: ckpt.get(key) for key in ['source', 'epoch', 'val_loss', 'initial_state_sha256', 'paired_manifest_sha256', 'seed']}
                     for source, ckpt in checkpoints.items()},
        'scope_note': ('Single Kitchen holdout; original Gaze-LLE; RetinaFace/fallback eye; MapAnything geometry; uniform evaluation after jitter training. Not the paper four-fold mean.' if checkpoints['pseudo'].get('config', {}).get('cache_version') == 2 else 'Single Kitchen holdout; original Gaze-LLE; head-box eye; fixed candidates. Not paper four-fold mean.'),
        'unit_note': 'No cm/metre conversion until official unit is verified; angular/2D metrics do not require physical scale.'}
    for source in ['pseudo', 'gt']:
        metrics[source + '_by_scene'] = {scene: metrics_for([r for r in predictions[source] if r['scene'] == scene], unit)
                                       for scene in sorted({r['scene'] for r in predictions[source]})}
    atomic_json(output / 'metrics.json', metrics)
    render_comparison(records, predictions, output)
    return metrics


def render_comparison(records, predictions, output):
    import cv2
    from PIL import Image, ImageDraw
    by_id = {source: {r['sample_id']: r for r in values} for source, values in predictions.items()}
    common = sorted(set(by_id['pseudo']) & set(by_id['gt']))
    scored = [(float(np.mean([by_id[s][sid]['distance_3d'] for s in ['pseudo', 'gt']])), sid)
              for sid in common if all(by_id[s][sid]['distance_3d'] is not None for s in ['pseudo', 'gt'])]
    criterion = 'mean 3D error of both methods on the same valid GT target'
    if not scored:
        criterion = 'mean 2D error of both methods on common valid GT views'
        for sid in common:
            values = [v['distance_2d'] for s in ['pseudo', 'gt'] for v in by_id[s][sid]['views'] if v['distance_2d'] is not None]
            if values:
                scored.append((float(np.mean(values)), sid))
    scored.sort()
    selected = {}
    if scored:
        for tag, index in [('best_joint_error', 0), ('median_joint_error', len(scored) // 2), ('worst_joint_error', len(scored) - 1)]:
            selected.setdefault(scored[index][1], []).append(tag)
    source_records = {r['sample_id']: r for r in records}
    gallery = []
    (output / 'montages').mkdir(exist_ok=True)
    for sid, selection in selected.items():
        original = source_records[sid]
        source_views = {v['camera']: v for v in original['views']}
        canvas = Image.new('RGB', (448 * 3, 500 * 2 + 70), '#111827')
        title = ImageDraw.Draw(canvas)
        title.text((12, 10), sid + ' | ' + ','.join(selection), fill='white')
        title.text((12, 32), 'Yellow: valid GT2D | Cyan: pseudo-trained | Magenta: GT2D-trained', fill='white')
        a, b = by_id['pseudo'][sid], by_id['gt'][sid]
        for camera_index, (view_a, view_b) in enumerate(zip(a['views'], b['views'])):
            name = view_a['camera']
            origin = source_views.get(name)
            panel = Image.new('RGB', (448, 500), '#374151')
            if origin is not None:
                image = cv2.imread(origin['image'])
                if image is not None:
                    image = cv2.resize(image, (448, 448))
                    S = np.diag([448 / origin['width'], 448 / origin['height'], 1.])
                    K = S @ np.asarray(origin['K'], float)
                    if origin.get('distortion'):
                        image = cv2.undistort(image, K, np.asarray(origin['distortion'], float), None, K)
                    panel.paste(Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)), (0, 0))
            draw = ImageDraw.Draw(panel)
            notes = []
            for label, xy, color, front in [('GT', view_a['gt_uv'], '#ffff00', True), ('P', view_a['predicted_uv'], '#00ffff', view_a['predicted_in_front']), ('S', view_b['predicted_uv'], '#ff00ff', view_b['predicted_in_front'])]:
                if not front:
                    notes.append(label + ':behind')
                    continue
                if xy is None:
                    notes.append(label + ':invalid')
                    continue
                x, y = np.asarray(xy) * 448
                if 0 <= x < 448 and 0 <= y < 448:
                    draw.ellipse((x - 7, y - 7, x + 7, y + 7), outline=color, width=3)
                    draw.text((x + 9, y - 5), label, fill=color)
                else:
                    notes.append(label + ':out')
            draw.text((8, 452), name + ' | ' + ','.join(notes), fill='white')
            draw.text((8, 474), f"Inout P={view_a['inout_probability']:.2f} S={view_b['inout_probability']:.2f}", fill='white')
            canvas.paste(panel, ((camera_index % 3) * 448, 70 + (camera_index // 3) * 500))
        filename = sid.replace('/', '_') + '.jpg'
        canvas.save(output / 'montages' / filename, quality=92)
        gallery.append({'sample_id': sid, 'selection': selection, 'image': 'montages/' + filename,
                        'pseudo_distance3d': a['distance_3d'], 'gt2d_supervised_distance3d': b['distance_3d'],
                        'coordinate_unit': a['coordinate_unit']})
    atomic_json(output / 'gallery.json', {'selection_criterion': criterion, 'examples': gallery})
    cards = ''.join('<section><h2>' + html.escape(item['sample_id']) + '</h2><p>' +
                    html.escape(', '.join(item['selection'])) + '</p><img src="' + item['image'] + '"></section>' for item in gallery)
    page = '<!doctype html><meta charset="utf-8"><title>MVGT comparison</title><style>body{background:#111827;color:white;font:16px sans-serif;margin:24px}img{max-width:100%}section{margin:28px 0}a{color:#67e8f9}</style><h1>Kitchen: same inputs, different 2D supervision</h1><p>' + html.escape(criterion) + '</p><p>Yellow GT; cyan pseudo-trained; magenta GT2D-trained. Missing GT is not drawn. 3D unit is provisional raw calibration unit.</p><p><a href="metrics.json">metrics</a> | <a href="gallery.json">selection record</a></p>' + cards
    (output / 'index.html').write_text(page)
