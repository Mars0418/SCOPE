"""Paired pseudo/GT-2D training with identical inputs, initialization and order."""
from __future__ import annotations
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import hashlib
import json
import random
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from .model import RayMarchingDecoder, self_supervised_loss
from .sampling import generate_queries, paired_seed

INPUT_KEYS = ('query_xyz_m', 'sampled_semantic', 'uv', 'delta', 'valid', 'K', 'RT', 'image_hw', 'scene_scale_m')
FULL_MAP_KEYS = ('query_xyz_m', 'semantic', 'depth_m', 'depth_valid', 'K', 'RT', 'image_hw', 'scene_scale_m')
SUPERVISION_KEYS = ('uv', 'location_valid', 'inout', 'inout_valid')


def read_jsonl(path):
    with Path(path).open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w') as fp:
        json.dump(value, fp, indent=2, ensure_ascii=False, allow_nan=False)
        fp.flush()
        os.fsync(fp.fileno())
    os.replace(tmp, path)


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as fp:
        for block in iter(lambda: fp.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(4)


def model_arguments(config):
    widths = config['model_channels']
    return dict(semantic_dim=widths['semantic'], depth_dim=widths['depth'], hidden=widths['hidden'], cameras=6,
                occlusion_epsilon=config.get('occlusion_epsilon', .05),
                occlusion_temperature=config.get('occlusion_temperature', .15),
                gate_gamma=config.get('geometric_gate_gamma', 10.))


def label_arrays(record):
    result = {key: np.asarray(record[key], dtype=np.bool_ if 'valid' in key else np.float32) for key in SUPERVISION_KEYS}
    if result['uv'].shape != (6, 2) or any(result[k].shape != (6,) for k in SUPERVISION_KEYS if k != 'uv'):
        raise ValueError('2D supervision does not use the fixed six-camera interface')
    if not np.isfinite(result['uv']).all() or not np.isfinite(result['inout']).all():
        raise ValueError('Supervision must replace missing values with finite zeros plus validity masks')
    return result


@lru_cache(maxsize=128)
def load_cache(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def pseudo_arrays(arrays):
    return label_arrays({key: arrays['pseudo_' + key] for key in SUPERVISION_KEYS})


def cache_path(record, manifest_path):
    value = Path(record['cache_path'])
    return str(value if value.is_absolute() else Path(manifest_path).parent / value)


def prepare_comparison(config, manifest_path, labels2d_path, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    seed_everything(config.get('seed', 42))
    labels = {r['sample_id']: r for r in read_jsonl(labels2d_path)}
    records, coverage, failures = [], {}, []
    for original in read_jsonl(manifest_path):
        record = dict(original)
        path = cache_path(record, manifest_path)
        with np.load(path, allow_pickle=False) as archive:
            needed = ['valid', 'query_xyz_m'] + ['pseudo_' + k for k in SUPERVISION_KEYS]
            arrays = {key: archive[key] for key in needed}
        valid_input = bool(np.asarray(arrays['valid']).any() and np.isfinite(arrays['query_xyz_m']).all())
        if not valid_input:
            failures.append({'sample_id': record['sample_id'], 'reason': 'no_valid_input_candidates'})
            continue
        record['cache_path'] = path
        if record['split'] in ('train', 'val'):
            pseudo = pseudo_arrays(arrays)
            gt = label_arrays(labels[record['sample_id']])
            # Availability only. Never check GT position versus the sampled gaze cone.
            if not pseudo['location_valid'].any() or not gt['location_valid'].any():
                failures.append({'sample_id': record['sample_id'], 'reason': 'not_in_shared_supervision_availability_intersection'})
                continue
            for source, supervision in [('pseudo', pseudo), ('gt', gt)]:
                key = record['split'] + ':' + source
                stats = coverage.setdefault(key, {'samples': 0, 'location_views': 0, 'inout_views': 0})
                stats['samples'] += 1
                stats['location_views'] += int(supervision['location_valid'].sum())
                stats['inout_views'] += int(supervision['inout_valid'].sum())
        records.append(record)
    model = RayMarchingDecoder(**model_arguments(config))
    init_path = output / 'initial_state.pt'
    if init_path.exists():
        previous = torch.load(init_path, map_location='cpu', weights_only=True)
        for name, value in model.state_dict().items():
            if not torch.equal(value, previous['state_dict'][name]):
                raise RuntimeError('Existing initialization differs from the locked configuration')
    else:
        torch.save({'state_dict': model.state_dict(), 'model_arguments': model_arguments(config),
                    'seed': config.get('seed', 42)}, init_path)
    paired = output / 'paired_manifest.jsonl'
    with paired.open('w') as fp:
        for record in records:
            fp.write(json.dumps(record) + '\n')
    summary = {
        'config': config, 'paired_manifest': str(paired), 'labels2d_path': str(Path(labels2d_path).resolve()),
        'source_manifest': str(Path(manifest_path).resolve()), 'source_manifest_sha256': file_hash(manifest_path),
        'labels2d_sha256': file_hash(labels2d_path), 'initial_state': str(init_path),
        'initial_state_sha256': file_hash(init_path), 'paired_manifest_sha256': file_hash(paired),
        'counts': {split: sum(r['split'] == split for r in records) for split in ('train', 'val', 'test')},
        'coverage': coverage, 'excluded_samples': failures,
        'selection_policy': 'shared input-valid train/val with at least one available 2D location per source; no GT cone filtering; test input-valid only',
        'supervision_policy': 'same decoder and target_distribution KL+BCE; only 2D label source differs; no 3D GT enters training',
        'sampling_note': ('full frozen maps; independent ray/bin distance jitter keyed by seed+sample ID+epoch; identical across label groups; uniform val/test' if config.get('cache_version') == 2 else 'identical cached fixed candidates'),
        'gate_note': 'sigmoid depth gate uses z/scene_scale for unit invariance',
        'coordinate_unit': config.get('coordinate_unit', records[0].get('coordinate_unit', 'raw_calibration_unit') if records else 'raw_calibration_unit'),
    }
    atomic_json(output / 'comparison.json', summary)
    return summary


class CachedDataset:
    def __init__(self, records, source, labels2d_path=None, seed=42):
        self.records = records
        self.source = source
        self.seed = seed
        self.epoch = 0
        self.jitter = False
        allowed = {r['sample_id'] for r in records if r['split'] in ('train', 'val')}
        self.labels = {}
        if source == 'gt':
            self.labels = {r['sample_id']: r for r in read_jsonl(labels2d_path)
                           if r['sample_id'] in allowed and r['split'] in ('train', 'val')}

    def set_epoch(self, epoch, jitter=False):
        self.epoch, self.jitter = int(epoch), bool(jitter)

    def item(self, index):
        record = self.records[index]
        arrays = load_cache(record['cache_path'])
        if int(arrays.get('cache_version', 1)) == 2:
            inputs = {k: np.array(arrays[k], copy=True) for k in FULL_MAP_KEYS if k != 'query_xyz_m'}
            inputs['query_xyz_m'] = generate_queries(arrays, record['sample_id'], self.epoch, self.seed, self.jitter)
        else:
            inputs = {k: np.array(arrays[k], copy=True) for k in INPUT_KEYS}
        if self.source == 'pseudo':
            supervision = pseudo_arrays(arrays)
        elif self.source == 'gt':
            supervision = label_arrays(self.labels[record['sample_id']])
        else:
            supervision = None
        return inputs, supervision, record['sample_id']

    def batch(self, indices, device):
        values = [self.item(int(i)) for i in indices]
        inputs = {k: torch.from_numpy(np.stack([v[0][k] for v in values])).to(device) for k in values[0][0]}
        labels = None if self.source == 'none' else {
            k: torch.from_numpy(np.stack([v[1][k] for v in values])).to(device) for k in SUPERVISION_KEYS}
        return inputs, labels, [v[2] for v in values]


def loss_parameters(config):
    return dict(kl_weight=config.get('kl_weight', 10.), semantic_temperature=config.get('semantic_temperature', .01),
                surface_temperature=config.get('surface_temperature', .05), roi=config.get('roi_threshold', .2))


def run_epoch(model, dataset, indices, device, config, optimizer=None):
    model.train(optimizer is not None)
    batch_size = config['optimizer']['batch_size']
    totals = {'kl_sum': 0., 'bce_sum': 0., 'spatial_samples': 0, 'inout_views': 0,
              'supervised_samples': 0, 'samples': 0, 'skipped_batches': 0}
    for offset in range(0, len(indices), batch_size):
        batch_indices = indices[offset:offset + batch_size]
        cache, supervision, _ = dataset.batch(batch_indices, device)
        with torch.set_grad_enabled(optimizer is not None):
            prediction = model(cache)
            loss, detail = self_supervised_loss(prediction, supervision, **loss_parameters(config))
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite real-data loss')
            ns, nv = int(detail['spatial_samples']), int(detail['inout_views'])
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                if int(detail['supervised_samples']):
                    loss.backward()
                    if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                        raise RuntimeError('Nonfinite real-data gradients')
                    optimizer.step()
                else:
                    totals['skipped_batches'] += 1
        totals['kl_sum'] += float(detail['kl']) * ns
        totals['bce_sum'] += float(detail['inout_bce']) * nv
        totals['spatial_samples'] += ns
        totals['inout_views'] += nv
        totals['supervised_samples'] += int(detail['supervised_samples'])
        totals['samples'] += len(batch_indices)
    totals['kl'] = totals.pop('kl_sum') / max(totals['spatial_samples'], 1)
    totals['inout_bce'] = totals.pop('bce_sum') / max(totals['inout_views'], 1)
    totals['loss'] = config.get('kl_weight', 10.) * totals['kl'] + totals['inout_bce']
    return totals


def smoke_real(comparison_path, source='pseudo', device='cuda', steps=12):
    comparison = json.loads(Path(comparison_path).read_text())
    config = comparison['config']
    seed_everything(config.get('seed', 42))
    records = [r for r in read_jsonl(comparison['paired_manifest']) if r['split'] in ('train', 'val')][:8]
    if not records:
        raise RuntimeError('No paired real samples for smoke')
    dataset = CachedDataset(records, source, comparison['labels2d_path'], config.get('seed', 42))
    init = torch.load(comparison['initial_state'], map_location='cpu', weights_only=True)
    model = RayMarchingDecoder(**init['model_arguments']).to(device)
    model.load_state_dict(init['state_dict'])
    optimizer = torch.optim.Adam(model.parameters(), lr=config['optimizer']['learning_rate'])
    inputs, labels, ids = dataset.batch(range(len(records)), device)
    with torch.no_grad():
        baseline_loss, _ = self_supervised_loss(model(inputs), labels, **loss_parameters(config))
    fixed_inputs, fixed_labels = inputs, labels
    losses = []
    for step in range(steps):
        dataset.set_epoch(step + 1, jitter=config.get('cache_version') == 2)
        inputs, labels, _ = dataset.batch(range(len(records)), device)
        optimizer.zero_grad(set_to_none=True)
        prediction = model(inputs)
        loss, details = self_supervised_loss(prediction, labels, **loss_parameters(config))
        if not int(details['supervised_samples']):
            raise RuntimeError('Real batch has no usable supervision')
        loss.backward()
        if not torch.isfinite(loss) or any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
            raise RuntimeError('Nonfinite loss or gradients')
        optimizer.step()
        losses.append(float(loss.detach()))
    with torch.no_grad():
        prediction = model(fixed_inputs)
        final_loss, _ = self_supervised_loss(prediction, fixed_labels, **loss_parameters(config))
    if not torch.isfinite(final_loss) or final_loss >= baseline_loss:
        raise RuntimeError('Real optimization did not lower uniform-probe loss')
    result = {'source': source, 'real_samples': ids, 'device': device, 'steps': steps, 'losses': losses,
              'fixed_probe_loss_before': float(baseline_loss), 'fixed_probe_loss_after': float(final_loss),
              'training_uses_jitter': config.get('cache_version') == 2,
              'probability_sum_max_error': float((prediction['probabilities'].sum(-1) - 1).abs().max()),
              'initial_state_sha256': comparison['initial_state_sha256'], 'coordinate_unit': comparison['coordinate_unit']}
    atomic_json(Path(comparison_path).parent / ('smoke_' + source + '.json'), result)
    return result


def train(comparison_path, source, output, device='cuda', epochs=None):
    comparison = json.loads(Path(comparison_path).read_text())
    config = comparison['config']
    seed = config.get('seed', 42)
    seed_everything(seed)
    if file_hash(comparison['initial_state']) != comparison['initial_state_sha256']:
        raise RuntimeError('Shared initialization changed')
    for path_key, hash_key in [('paired_manifest', 'paired_manifest_sha256'), ('labels2d_path', 'labels2d_sha256')]:
        if file_hash(comparison[path_key]) != comparison[hash_key]:
            raise RuntimeError('Locked comparison artifact changed: ' + path_key)
    records = read_jsonl(comparison['paired_manifest'])
    train_records = [r for r in records if r['split'] == 'train']
    val_records = [r for r in records if r['split'] == 'val']
    if not train_records or not val_records:
        raise RuntimeError('Training needs nonempty paired train and validation splits')
    train_data = CachedDataset(train_records, source, comparison['labels2d_path'], seed)
    val_data = CachedDataset(val_records, source, comparison['labels2d_path'], seed)
    init = torch.load(comparison['initial_state'], map_location='cpu', weights_only=True)
    model = RayMarchingDecoder(**init['model_arguments']).to(device)
    model.load_state_dict(init['state_dict'])
    optimizer = torch.optim.Adam(model.parameters(), lr=config['optimizer']['learning_rate'])
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    maximum = epochs if epochs is not None else config['optimizer']['epochs']
    patience, best, bad, history = config['optimizer']['patience'], float('inf'), 0, []
    started = time.monotonic()
    best_epoch = 0
    for epoch in range(1, maximum + 1):
        order = np.random.default_rng(seed + epoch).permutation(len(train_records))
        order_hash = hashlib.sha256('\n'.join(train_records[i]['sample_id'] for i in order).encode()).hexdigest()
        train_data.set_epoch(epoch, jitter=config.get('cache_version') == 2)
        val_data.set_epoch(0, jitter=False)
        sampling_hash = hashlib.sha256('\n'.join(str(paired_seed(train_records[i]['sample_id'], epoch, seed)) for i in order).encode()).hexdigest()
        train_stats = run_epoch(model, train_data, order, device, config, optimizer)
        with torch.no_grad():
            val_stats = run_epoch(model, val_data, np.arange(len(val_records)), device, config)
        if not val_stats['supervised_samples']:
            raise RuntimeError('Validation split has no usable supervision')
        entry = {'epoch': epoch, 'train': train_stats, 'val': val_stats, 'order_sha256': order_hash,
                 'sampling_seed_sha256': sampling_hash,
                 'elapsed_seconds': time.monotonic() - started}
        history.append(entry)
        print(json.dumps(entry), flush=True)
        if val_stats['loss'] < best:
            best, best_epoch, bad = val_stats['loss'], epoch, 0
            checkpoint = {'state_dict': model.state_dict(), 'model_arguments': init['model_arguments'],
                          'source': source, 'epoch': epoch, 'val_loss': best,
                          'initial_state_sha256': comparison['initial_state_sha256'],
                          'paired_manifest_sha256': comparison['paired_manifest_sha256'],
                          'seed': seed, 'config': config, 'coordinate_unit': comparison['coordinate_unit']}
            torch.save(checkpoint, output / 'best.pt.tmp')
            os.replace(output / 'best.pt.tmp', output / 'best.pt')
        else:
            bad += 1
        atomic_json(output / 'history.json', history)
        atomic_json(output / 'run.json', {'status': 'training', 'source': source, 'epochs_completed': epoch,
                    'epoch_budget': maximum, 'best_epoch': best_epoch, 'best_validation_loss': best,
                    'initial_state_sha256': comparison['initial_state_sha256'], 'paired_manifest_sha256': comparison['paired_manifest_sha256'],
                    'seed': seed, 'checkpoint_selection': 'own supervision source validation KL+BCE; no GT metric selection for pseudo'})
        if bad >= patience:
            break
    result = json.loads((output / 'run.json').read_text())
    result.update(status='complete', elapsed_seconds=time.monotonic() - started, train_samples=len(train_records),
                  validation_samples=len(val_records), source_coverage=comparison['coverage'])
    atomic_json(output / 'run.json', result)
    return result
