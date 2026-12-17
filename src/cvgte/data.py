"""MVGT index: model inputs and evaluation labels are separate files."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def find_release(root):
    root = Path(root)
    if (root / 'Data').is_dir():
        return root
    candidates = [p.parent for p in root.glob('*/Data') if p.is_dir()]
    if len(candidates) == 1:
        return candidates[0]
    raise FileNotFoundError(f'Extracted MVGT Data/ not found under {root}; ZIP download/extraction pending')


def calibration(folder, filename):
    import cv2
    directory = folder / 'Calibration'
    if not (directory / 'extri.yml').exists():
        frame = int(Path(filename).stem)
        matches = []
        for candidate in folder.glob('Calib*_*to*'):
            lo, hi = map(int, candidate.name.split('_')[-1].split('to'))
            if lo <= frame <= hi:
                matches.append(candidate)
        if len(matches) != 1:
            raise ValueError(f'No unique calibration for {folder.name}/{filename}: {matches}')
        directory = matches[0]
    return directory


def read_cameras(directory, names, scale):
    import cv2
    intr = cv2.FileStorage(str(directory / 'intri.yml'), cv2.FILE_STORAGE_READ)
    ext = cv2.FileStorage(str(directory / 'extri.yml'), cv2.FILE_STORAGE_READ)
    result = {}
    try:
        for name in names:
            K = intr.getNode(f'K_{name}').mat()
            rvec, tvec = ext.getNode(f'R_{name}').mat(), ext.getNode(f'T_{name}').mat()
            if K is None or rvec is None or tvec is None:
                raise ValueError(f'Missing calibration node for {name}')
            if rvec.shape == (3, 3):
                R = rvec
            elif rvec.size == 3:
                R = cv2.Rodrigues(rvec.reshape(3, 1))[0]
            else:
                raise ValueError(f'Unknown rotation shape {rvec.shape} for {name}')
            if not np.allclose(R @ R.T, np.eye(3), atol=1e-5) or np.linalg.det(R) < .99:
                raise ValueError(f'Invalid camera rotation for {name}')
            RT = np.c_[R, tvec.reshape(3) * scale]
            distortion = intr.getNode(f'dist_{name}').mat()
            result[name] = {'K': K.tolist(), 'RT': RT.tolist(), 'distortion': [] if distortion is None else distortion.reshape(-1).tolist()}
    finally:
        intr.release(); ext.release()
    return result


def audit(root):
    release = find_release(root)
    data = release / 'Data'
    scenes = sorted(p.name for p in data.iterdir() if p.is_dir())
    return {'root': str(release), 'scenes': scenes,
            'images': sum(1 for _ in data.rglob('*.jpg')) + sum(1 for _ in data.rglob('*.png')),
            'annotation_folders': [p.name for p in release.iterdir() if p.is_dir() and p.name.startswith('Annotations')],
            'calibration_files': sum(1 for _ in data.rglob('extri.yml')),
            'triangulated_label_files': sum(1 for _ in release.rglob('triangulate_3d/*.json'))}


def index_release(root, output, config):
    from PIL import Image
    release, output = find_release(root), Path(output)
    scale = config.get('dataset_units_to_m')
    if scale is None or scale <= 0:
        raise ValueError('dataset_units_to_m is unset; verify release coordinate units before generating metre coordinates')
    annotation_root = release / config.get('annotations_directory', 'Annotations')
    if not annotation_root.is_dir() and config.get('annotations_directory') is None:
        annotation_root = release / 'Annotations_facevis'  # Legacy synthetic fixtures only.
    if not annotation_root.is_dir():
        raise FileNotFoundError(f'Annotation folder missing: {annotation_root}')
    subjects = sorted(p for p in (release / 'Data').glob('*/*') if p.is_dir())
    records, evaluation = [], []
    validation_subjects = set()
    for scene in config['train_scenes']:
        groups = [p for p in subjects if p.parent.name.lower() == scene.lower()]
        groups.sort(key=lambda p: hashlib.sha256(f'{config["seed"]}:{p.parent.name}:{p.name}'.encode()).hexdigest())
        count = min(len(groups) - 1, max(1, math.ceil(len(groups) * config['validation_fraction']))) if len(groups) > 1 else 0
        validation_subjects.update(str(p) for p in groups[:count])
    for folder in subjects:
        scene, subject = folder.parent.name, folder.name
        allowed = {s.lower() for s in config['train_scenes']} | {config['test_scene'].lower()}
        if scene.lower() not in allowed:
            continue
        entries = json.loads((annotation_root / scene / f'{subject}.json').read_text())
        tri_path = annotation_root / scene / 'triangulate_3d' / f'{subject}.json'
        tri_entries = json.loads(tri_path.read_text()) if tri_path.exists() else []
        tri = {Path(str(item['filename'])).stem: item for item in tri_entries}
        split = 'test' if scene.lower() == config['test_scene'].lower() else ('val' if str(folder) in validation_subjects else 'train')
        for item in entries:
            filename = item['filename']
            names = sorted(k for k in item if k.startswith('Cam'))
            cameras = read_cameras(calibration(folder, filename), names, scale)
            sample_id = f'{scene}/{subject}/{Path(filename).stem}'
            views, eval_views = [], []
            for name in names:
                image = folder / 'Images' / name / filename
                if not image.exists():
                    continue
                with Image.open(image) as handle:
                    width, height = handle.size
                head = item[name].get('head', [])
                bbox = [head[0], head[1], head[0] + head[2], head[1] + head[3]] if len(head) == 4 else None
                views.append({'camera': name, 'image': str(image), 'width': width, 'height': height, 'head_bbox_xyxy': bbox, **cameras[name]})
                coordinates = item[name].get('coordinate', [])
                visibility = str(item[name].get('visibility', '')).lower()
                eval_views.append({'camera': name, 'gaze_xy_px': coordinates if len(coordinates) == 2 else None,
                                   'visibility': visibility, 'in_frame_label': visibility != 'false' if visibility in ['true', 'false', 'occlusion'] else None,
                                   'distance_2d_valid': visibility == 'true' and len(coordinates) == 2,
                                   'face_visibility': item[name].get('Face_vis')})
            records.append({'sample_id': sample_id, 'scene': scene, 'subject': subject, 'split': split, 'views': views,
                            'minimum_two_heads': sum(v['head_bbox_xyxy'] is not None for v in views) >= 2})
            label = tri.get(Path(filename).stem, {})
            def point(key):
                value, error = label.get(key, []), label.get(f'{key}_err')
                valid = len(value) == 3 and error is not None and np.isfinite(error) and error <= 35 and np.isfinite(value).all()
                return {'xyz_m': (np.asarray(value) * scale).tolist() if valid else None, 'reprojection_error_px': error, 'valid': bool(valid)}
            evaluation.append({'sample_id': sample_id, 'views': eval_views, 'eye_3d': point('eye'), 'target_3d': point('target')})
    output.mkdir(parents=True, exist_ok=True)
    for name, values in [('inputs.jsonl', records), ('evaluation_only.jsonl', evaluation)]:
        with (output / name).open('w', encoding='utf-8') as handle:
            for value in values:
                handle.write(json.dumps(value) + '\n')
    summary = {'samples': len(records), 'samples_with_two_heads': sum(r['minimum_two_heads'] for r in records),
               'split_counts': {s: sum(r['split'] == s for r in records) for s in ['train', 'val', 'test']},
               'coordinate_units_to_m': scale, 'gt_separated': True,
               'coordinate_unit': config.get('coordinate_unit', 'metre'),
               'units_verified': config.get('units_verified', True),
               'scale_note': 'Identity numeric scale, not metre conversion' if not config.get('units_verified', True) else 'Verified metric conversion'}
    (output / 'summary.json').write_text(json.dumps(summary, indent=2))
    return summary
