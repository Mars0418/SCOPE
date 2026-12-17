"""Independent, GT-free direct-XYZ input cache and frozen offline DINO."""
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .adapters import asset_paths
from .preprocess import canonical_camera, undistort_pixel
from .training import atomic_json, file_hash, read_jsonl, label_arrays
from .model_xyz import INPUT_KEYS


def camera_normalization(RT, valid):
    RT = np.asarray(RT, np.float64)
    centers = -np.einsum('vji,vj->vi', RT[..., :3], RT[..., 3])
    available = centers[np.asarray(valid, bool)]
    if len(available) < 2:
        raise ValueError('Two separated calibrated cameras needed to determine scale')
    distances = np.linalg.norm(available[:, None] - available[None], axis=-1)
    distances = distances[np.triu_indices(len(available), 1)]
    distances = distances[distances > 1e-8]
    if not len(distances):
        raise ValueError('Degenerate camera-center scale')
    return available.mean(0).astype(np.float32), np.float32(np.median(distances))


def canonical_inputs(record, size=448):
    views = record['views']
    if len(views) != 6 or [v['camera'] for v in views] != ['Cam' + str(i) for i in range(1, 7)]:
        raise ValueError('Locked MVGT protocol requires six ordered calibrated views')
    K, RT = [], []
    boxes, heads = [], []
    for view in views:
        camera = canonical_camera(view, size)
        K.append(camera); RT.append(view['RT'])
        box = view.get('head_bbox_xyxy')
        if box is None:
            boxes.append([0, 0, 0, 0]); heads.append(False)
            continue
        x1, y1, x2, y2 = box
        corners = undistort_pixel([[x1, y1], [x2, y1], [x1, y2], [x2, y2]], view, camera)
        corrected = np.clip(np.r_[corners.min(0), corners.max(0)] / size, 0, 1)
        valid = bool(np.isfinite(corrected).all() and (corrected[2:] > corrected[:2]).all())
        boxes.append(corrected if valid else [0, 0, 0, 0]); heads.append(valid)
    K, RT = np.asarray(K, np.float32), np.asarray(RT, np.float32)
    if not np.isfinite(K).all() or not np.isfinite(RT).all():
        raise ValueError('Nonfinite input calibration')
    valid = np.ones(len(views), bool)
    origin, scale = camera_normalization(RT, valid)
    return dict(K=K, RT=RT, head_bbox=np.asarray(boxes, np.float32),
                head_valid=np.asarray(heads, bool), view_valid=valid,
                image_hw=np.full((6, 2), size, np.float32), world_origin=origin, world_scale=scale)


class FrozenDINO(nn.Module):
    def __init__(self, root, device='cuda'):
        super().__init__()
        root = Path(root)
        assets = asset_paths(root, ['dino'])
        os.environ['XFORMERS_DISABLED'] = '1'
        self.model = torch.hub.load(str(root / 'src/vendor/dinov2'), 'dinov2_vitl14',
                                    source='local', pretrained=False)
        self.model.load_state_dict(torch.load(assets['dino'], map_location='cpu', weights_only=True), strict=True)
        self.requires_grad_(False).eval().to(device)
        self.device = device

    @torch.inference_mode()
    def infer(self, images):
        images = np.stack(images).transpose(0, 3, 1, 2).copy()
        tensor = torch.from_numpy(images).float().to(self.device) / 255
        tensor = (tensor - tensor.new_tensor([.485, .456, .406])[None, :, None, None]) / tensor.new_tensor([.229, .224, .225])[None, :, None, None]
        features = self.model.forward_features(tensor)['x_norm_patchtokens']
        return features.reshape(len(images), 32, 32, 1024).permute(0, 3, 1, 2).half().cpu().numpy()


def load_images(record, inputs):
    import cv2
    images = []
    for index, view in enumerate(record['views']):
        image = cv2.imread(view['image'])
        if image is None:
            raise ValueError('Unreadable source image: ' + view['image'])
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        size = int(inputs['image_hw'][index, 0])
        image = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
        distortion = np.asarray(view.get('distortion') or np.zeros(5), np.float64)
        K = inputs['K'][index].astype(np.float64)
        images.append(cv2.undistort(image, K, distortion, None, K))
    return images


def reusable_semantic(root, record, inputs, dino_hash):
    base = Path(root) / 'outputs/mvgt_preprocessed_full_v2'
    name = record['sample_id'].replace('/', '__') + '.npz'
    candidates = [base / 'cache' / name] + list((base / 'shards').glob('*/cache/' + name))
    for path in candidates:
        if not path.is_file():
            continue
        provenance = path.parent.parent / 'provenance.json'
        if not provenance.is_file():
            continue
        info = json.loads(provenance.read_text())
        if info.get('asset_sha256', {}).get('dino') != dino_hash:
            continue
        try:
            with np.load(path, allow_pickle=False) as cache:
                if not np.allclose(cache['K'], inputs['K'], atol=1e-4) or not np.allclose(cache['RT'], inputs['RT'], atol=1e-4):
                    continue
                semantic = cache['semantic']
                if semantic.shape != (6, 1024, 32, 32) or not np.isfinite(semantic).all():
                    continue
                return semantic.astype(np.float16), str(path)
        except (ValueError, OSError, KeyError):
            continue
    return None, None


def prepare_inputs(root, output, limit=None):
    root, output = Path(root), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'cache').mkdir(exist_ok=True)
    locked = root / 'outputs/compare_full_v1/comparison.json'
    prior = json.loads(locked.read_text())
    if file_hash(prior['paired_manifest']) != prior['paired_manifest_sha256']:
        raise RuntimeError('Original locked sample manifest changed')
    if file_hash(prior['labels2d_path']) != prior['labels2d_sha256']:
        raise RuntimeError('Original canonical 2D GT labels changed')
    records = read_jsonl(prior['paired_manifest'])
    counts = {s: sum(r['split'] == s for r in records) for s in ('train', 'val', 'test')}
    if counts != dict(train=1234, val=208, test=582):
        raise RuntimeError('Locked v1 split sizes changed')
    assets = json.loads((root / 'outputs/assets/manifest.json').read_text())
    dino_hash = assets['assets']['dino']['sha256']
    provenance = dict(version='dino-xyz-v1', dino_sha256=dino_hash,
        locked_manifest_sha256=prior['paired_manifest_sha256'], canonical_gt2d_sha256=prior['labels2d_sha256'],
        image_plane='448 square, undistorted, same scaled K; ImageNet normalized',
        allowed_inputs=list(INPUT_KEYS), coordinate_unit='raw_calibration_unit',
        source_sha256={name: file_hash(root / 'src/cvgte' / name) for name in ('xyz_data.py', 'model_xyz.py')},
        pseudo_note='Copied original v1 labels, including historical GaT consistency filtering; no GaT model/input in new branch')
    digest = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
    previous = output / 'cache_provenance.json'
    if previous.exists() and json.loads(previous.read_text())['digest'] != digest:
        raise RuntimeError('Cache code/provenance changed; use a new output directory')
    atomic_json(previous, dict(provenance, digest=digest))
    selected = [r for r in records if r['split'] == 'train'][:limit] if limit else records
    ready, labels, reuse_count, extracted = [], [], 0, 0
    network = None
    for index, original in enumerate(selected):
        path = output / 'cache' / (original['sample_id'].replace('/', '__') + '.npz')
        inputs = canonical_inputs(original)
        feature_source = 'existing_direct_cache'
        if path.exists():
            with np.load(path, allow_pickle=False) as archive:
                if str(archive['provenance_digest']) != digest or set(archive.files) != set(INPUT_KEYS) | {'provenance_digest'}:
                    raise RuntimeError('Existing direct cache incompatible: ' + str(path))
        else:
            semantic, feature_source = reusable_semantic(root, original, inputs, dino_hash)
            if semantic is not None:
                reuse_count += 1
            else:
                if network is None:
                    network = FrozenDINO(root)
                    if any(p.requires_grad for p in network.parameters()):
                        raise RuntimeError('Frozen DINO unexpectedly trainable')
                semantic = network.infer(load_images(original, inputs))
                extracted += 1
                feature_source = 'frozen_dino_only'
            if not np.isfinite(semantic).all():
                raise RuntimeError('Nonfinite DINO features')
            values = dict(inputs, semantic=semantic, provenance_digest=np.asarray(digest))
            temporary = path.with_suffix('.npz.part')
            with temporary.open('wb') as handle:
                np.savez(handle, **values)
            os.replace(temporary, path)
        with np.load(original['cache_path'], allow_pickle=False) as old:
            labels.append(dict(sample_id=original['sample_id'], split=original['split'],
                **{key: old['pseudo_' + key].tolist() for key in ('uv', 'location_valid', 'inout', 'inout_valid')}))
        record = {key: original[key] for key in ('sample_id', 'scene', 'subject', 'split', 'views')}
        ready.append(dict(record, cache_path=str(path), feature_source=feature_source, coordinate_unit='raw_calibration_unit'))
        atomic_json(output / ('prepare_smoke_progress.json' if limit else 'prepare_progress.json'),
                    dict(ready=len(ready), requested=len(selected), reused_v2=reuse_count, extracted_dino=extracted,
                         last_sample_id=original['sample_id']))
        if (index + 1) % 25 == 0 or limit:
            print(json.dumps(dict(ready=len(ready), requested=len(selected), reused=reuse_count, extracted=extracted)), flush=True)
    prefix = 'smoke_' if limit else ''
    for name, rows in [(prefix + 'manifest.jsonl', ready), (prefix + 'labels_pseudo.jsonl', labels)]:
        temporary = output / (name + '.part')
        with temporary.open('w') as handle:
            for row in rows:
                handle.write(json.dumps(row, allow_nan=False) + '\n')
        os.replace(temporary, output / name)
    result = dict(status='complete', requested=len(selected), ready=len(ready), counts=counts,
        reused_v2=reuse_count, extracted_dino=extracted, cache_provenance_digest=digest,
        locked_v1_comparison=str(locked), gt_labels2d_path=prior['labels2d_path'],
        evaluation_labels_path=str(root / 'outputs/mvgt_preprocessed_full_v1/evaluation_only.jsonl'))
    atomic_json(output / (prefix + 'prepare_summary.json'), result)
    return result


@lru_cache(maxsize=16)
def input_cache(path):
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != set(INPUT_KEYS) | {'provenance_digest'}:
            raise ValueError('Unexpected direct-model input fields')
        return {key: archive[key] for key in INPUT_KEYS}


class DirectDataset:
    def __init__(self, records, labels_path=None):
        self.records = records
        ids = {r['sample_id'] for r in records}
        self.labels = ({r['sample_id']: label_arrays(r) for r in read_jsonl(labels_path) if r['sample_id'] in ids}
                       if labels_path else None)

    def batch(self, indices, device):
        records = [self.records[int(i)] for i in indices]
        values = [input_cache(r['cache_path']) for r in records]
        inputs = {key: torch.from_numpy(np.stack([value[key] for value in values])).to(device) for key in INPUT_KEYS}
        labels = ({key: torch.from_numpy(np.stack([self.labels[r['sample_id']][key] for r in records])).to(device)
                   for key in ('uv', 'location_valid', 'inout', 'inout_valid')} if self.labels is not None else None)
        return inputs, labels, [r['sample_id'] for r in records]
