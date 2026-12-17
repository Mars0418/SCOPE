"""Paired direct-XYZ experiments, with no 3D label access during training."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from .model_xyz import MultiViewXYZDecoder, direct_xyz_loss, normalized_projection
from .xyz_data import prepare_inputs, DirectDataset, input_cache, INPUT_KEYS
from .training import atomic_json, file_hash, read_jsonl, seed_everything
from .evaluation import valid_point, metrics_for, render_comparison

ROOT = Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project')
OUTPUT = ROOT / 'outputs/dino_xyz_v1'
CONFIG = dict(seed=42, coordinate_unit='raw_calibration_unit',
    model=dict(semantic_dim=1024, dimension=256, heads=8, local_layers=2, decoder_layers=3, dropout=.1),
    optimizer=dict(name='Adam', learning_rate=1e-4, batch_size=8, epochs=100, patience=10, gradient_clip=1.),
    loss=dict(beta=.01, front_weight=.1), precision='float32',
    checkpoint_selection='Own-source validation reprojection+BCE+positive-depth loss; no test GT selection')


def load_model(output, device, source=None):
    path = output / source / 'best.pt' if source else output / 'initial_state.pt'
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    model = MultiViewXYZDecoder(**checkpoint['model_arguments']).to(device)
    model.load_state_dict(checkpoint['state_dict'])
    return model, checkpoint


def label_path(output, source, smoke=False):
    if source == 'pseudo':
        return output / ('smoke_labels_pseudo.jsonl' if smoke else 'labels_pseudo.jsonl')
    return Path(json.loads((output / ('smoke_prepare_summary.json' if smoke else 'prepare_summary.json')).read_text())['gt_labels2d_path'])


def establish(output):
    config = CONFIG
    seed_everything(config['seed'])
    model = MultiViewXYZDecoder(**config['model'])
    path = output / 'initial_state.pt'
    if path.exists():
        previous = torch.load(path, map_location='cpu', weights_only=True)
        if previous['model_arguments'] != config['model'] or any(not torch.equal(v, previous['state_dict'][k]) for k, v in model.state_dict().items()):
            raise RuntimeError('Shared initialization/config changed')
    else:
        torch.save(dict(state_dict=model.state_dict(), model_arguments=config['model'], seed=config['seed']), path)
    provenance = json.loads((output / 'cache_provenance.json').read_text())
    result = dict(config=config, initial_state=str(path), initial_state_sha256=file_hash(path),
        parameter_count=sum(p.numel() for p in model.parameters()), allowed_inputs=list(INPUT_KEYS),
        cache_provenance_digest=provenance['digest'],
        source_sha256={name: file_hash(ROOT / 'src/cvgte' / name)
                       for name in ('model_xyz.py', 'xyz_data.py', 'xyz_experiment.py')})
    if (output / 'manifest.jsonl').exists():
        records = read_jsonl(output / 'manifest.jsonl')
        result.update(paired_manifest=str(output / 'manifest.jsonl'),
            paired_manifest_sha256=file_hash(output / 'manifest.jsonl'),
            pseudo_labels_sha256=file_hash(label_path(output, 'pseudo')),
            gt_labels_sha256=file_hash(label_path(output, 'gt')),
            counts={s: sum(r['split'] == s for r in records) for s in ('train', 'val', 'test')})
    atomic_json(output / 'comparison.json', result)
    return result


def run_epoch(model, dataset, order, optimizer=None):
    model.train(optimizer is not None)
    totals = dict(localization=0., front=0., inout_bce=0., spatial_samples=0, inout_views=0, supervised_samples=0, samples=0)
    device = next(model.parameters()).device
    for offset in range(0, len(order), CONFIG['optimizer']['batch_size']):
        inputs, labels, _ = dataset.batch(order[offset:offset + CONFIG['optimizer']['batch_size']], device)
        with torch.set_grad_enabled(optimizer is not None):
            prediction = model(inputs)
            loss, detail = direct_xyz_loss(prediction, labels, **CONFIG['loss'])
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite direct-XYZ loss')
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                if int(detail['supervised_samples']):
                    loss.backward()
                    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), CONFIG['optimizer']['gradient_clip'], error_if_nonfinite=True)
                    optimizer.step()
        ns, nv = int(detail['spatial_samples']), int(detail['inout_views'])
        totals['localization'] += float(detail['localization']) * ns
        totals['front'] += float(detail['front']) * ns
        totals['inout_bce'] += float(detail['inout_bce']) * nv
        totals['spatial_samples'] += ns; totals['inout_views'] += nv
        totals['supervised_samples'] += int(detail['supervised_samples'])
        totals['samples'] += len(inputs['semantic'])
    for name in ('localization', 'front'):
        totals[name] /= max(totals['spatial_samples'], 1)
    totals['inout_bce'] /= max(totals['inout_views'], 1)
    totals['loss'] = totals['localization'] + totals['inout_bce'] + CONFIG['loss']['front_weight'] * totals['front']
    return totals


def smoke(output, device='cuda', steps=200):
    establish(output)
    records = read_jsonl(output / 'smoke_manifest.jsonl')
    if len(records) != 8 or any(r['split'] != 'train' for r in records):
        raise RuntimeError('Smoke must use exactly eight training samples')
    results = {}
    for source in ('pseudo', 'gt'):
        seed_everything(CONFIG['seed'])
        model, _ = load_model(output, device)
        dataset = DirectDataset(records, label_path(output, source, True))
        optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG['optimizer']['learning_rate'])
        with torch.no_grad():
            before = run_epoch(model, dataset, np.arange(8))
        history = []
        started = time.monotonic()
        for step in range(1, steps + 1):
            result = run_epoch(model, dataset, np.arange(8), optimizer)
            if step % 20 == 0:
                history.append(dict(step=step, **result))
                print(json.dumps(dict(smoke_source=source, step=step, loss=result['loss'], seconds=time.monotonic()-started)), flush=True)
        with torch.no_grad():
            after = run_epoch(model, dataset, np.arange(8))
        passed = bool(np.isfinite(after['loss']) and after['loss'] < before['loss'])
        results[source] = dict(passed=passed, before=before, after=after, steps=steps,
                               sample_ids=[r['sample_id'] for r in records], history=history)
        atomic_json(output / 'smoke.json', dict(status='running', results=results))
        if not passed:
            raise RuntimeError('Eight-sample fit did not decrease for ' + source)
    summary = dict(status='complete', passed=True, results=results,
                   note='Training-only fit establishes the chain, not generalization')
    atomic_json(output / 'smoke.json', summary)
    return summary


def train(output, source, device='cuda'):
    if not json.loads((output / 'smoke.json').read_text()).get('passed'):
        raise RuntimeError('Successful smoke gate required before full training')
    comparison = json.loads((output / 'comparison.json').read_text())
    for name, digest in [(output / 'initial_state.pt', comparison['initial_state_sha256']),
                         (output / 'manifest.jsonl', comparison['paired_manifest_sha256']),
                         (label_path(output, 'pseudo'), comparison['pseudo_labels_sha256']),
                         (label_path(output, 'gt'), comparison['gt_labels_sha256'])]:
        if file_hash(name) != digest:
            raise RuntimeError('Locked paired artifact changed: ' + str(name))
    for name, digest in comparison['source_sha256'].items():
        if file_hash(ROOT / 'src/cvgte' / name) != digest:
            raise RuntimeError('Frozen experiment implementation changed: ' + name)
    seed_everything(CONFIG['seed'])
    model, _ = load_model(output, device)
    records = read_jsonl(output / 'manifest.jsonl')
    training = [r for r in records if r['split'] == 'train']
    validation = [r for r in records if r['split'] == 'val']
    train_data = DirectDataset(training, label_path(output, source))
    val_data = DirectDataset(validation, label_path(output, source))
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG['optimizer']['learning_rate'])
    destination = output / source
    destination.mkdir(exist_ok=True)
    if (destination / 'history.json').exists():
        raise RuntimeError('Refusing to overwrite prior training; choose new experiment directory')
    history, best, bad, best_epoch = [], float('inf'), 0, 0
    started = time.monotonic()
    for epoch in range(1, CONFIG['optimizer']['epochs'] + 1):
        order = np.random.default_rng(CONFIG['seed'] + epoch).permutation(len(training))
        train_stats = run_epoch(model, train_data, order, optimizer)
        with torch.no_grad():
            val_stats = run_epoch(model, val_data, np.arange(len(validation)))
        order_digest = hashlib.sha256('\n'.join(training[i]['sample_id'] for i in order).encode()).hexdigest()
        history.append(dict(epoch=epoch, train=train_stats, val=val_stats,
            order_sha256=order_digest, elapsed_seconds=time.monotonic()-started))
        print(json.dumps(dict(source=source, **history[-1])), flush=True)
        if val_stats['loss'] < best:
            best, bad, best_epoch = val_stats['loss'], 0, epoch
            checkpoint = dict(state_dict=model.state_dict(), model_arguments=CONFIG['model'],
                source=source, epoch=epoch, val_loss=best, seed=CONFIG['seed'],
                initial_state_sha256=comparison['initial_state_sha256'],
                paired_manifest_sha256=comparison['paired_manifest_sha256'], config=CONFIG,
                coordinate_unit='raw_calibration_unit')
            torch.save(checkpoint, destination / 'best.pt.tmp')
            os.replace(destination / 'best.pt.tmp', destination / 'best.pt')
        else:
            bad += 1
        atomic_json(destination / 'history.json', history)
        atomic_json(destination / 'run.json', dict(status='training', source=source, epochs_completed=epoch,
            best_epoch=best_epoch, best_validation_loss=best, elapsed_seconds=time.monotonic()-started,
            initial_state_sha256=comparison['initial_state_sha256'], paired_manifest_sha256=comparison['paired_manifest_sha256']))
        if bad >= CONFIG['optimizer']['patience']:
            break
    result = json.loads((destination / 'run.json').read_text())
    result['status'] = 'complete'
    atomic_json(destination / 'run.json', result)
    return result


def evaluate(output, device='cuda'):
    comparison = json.loads((output / 'comparison.json').read_text())
    if file_hash(output / 'manifest.jsonl') != comparison['paired_manifest_sha256']:
        raise RuntimeError('Evaluation manifest changed')
    prep = json.loads((output / 'prepare_summary.json').read_text())
    records = [r for r in read_jsonl(output / 'manifest.jsonl') if r['split'] == 'test']
    gt2 = {r['sample_id']: r for r in read_jsonl(prep['gt_labels2d_path']) if r['split'] == 'test'}
    gt3 = {r['sample_id']: r for r in read_jsonl(prep['evaluation_labels_path'])}
    dataset = DirectDataset(records)
    models, checkpoints = {}, {}
    for source in ('pseudo', 'gt'):
        model, ckpt = load_model(output, device, source)
        model.eval(); models[source], checkpoints[source] = model, ckpt
        for key in ('initial_state_sha256', 'paired_manifest_sha256'):
            if ckpt[key] != comparison[key]:
                raise RuntimeError('Evaluation checkpoint lock differs')
    predictions = dict(pseudo=[], gt=[])
    with torch.no_grad():
        for offset in range(0, len(records), 8):
            group = list(range(offset, min(offset+8, len(records))))
            inputs, _, ids = dataset.batch(group, device)
            for source, model in models.items():
                result = model(inputs)
                xyz = result['gaze_xyz'].cpu().numpy()
                uv = normalized_projection(result['gaze_xyz'], inputs, epsilon=1e-8, positive_only=False)[0].cpu().numpy()
                probability = result['inout_probability'].cpu().numpy()
                if not np.isfinite(xyz).all() or not np.isfinite(uv).all() or not np.isfinite(probability).all():
                    raise RuntimeError('Nonfinite test prediction: ' + source)
                for j, index in enumerate(group):
                    row, sid = records[index], ids[j]
                    target = valid_point(gt3.get(sid, {}).get('target_3d', {}))
                    eye = valid_point(gt3.get(sid, {}).get('eye_3d', {}))
                    angle = None
                    if target is not None and eye is not None:
                        a, b = xyz[j]-eye, target-eye
                        if np.linalg.norm(a) > 1e-10 and np.linalg.norm(b) > 1e-10:
                            angle = float(np.degrees(np.arccos(np.clip(a@b/np.linalg.norm(a)/np.linalg.norm(b), -1, 1))))
                    views = []
                    for c, camera in enumerate(gt2[sid]['cameras']):
                        label = gt2[sid]
                        valid = bool(label['location_valid'][c])
                        z = float(inputs['RT'][j,c,2,:3].cpu().numpy() @ xyz[j] + inputs['RT'][j,c,2,3].item())
                        views.append(dict(camera=camera, predicted_uv=uv[j,c].tolist(), predicted_camera_z=z,
                            predicted_in_front=z>0, projected_finite=True,
                            gt_uv=label['uv'][c] if valid else None, distance_2d_valid=valid,
                            distance_2d=float(np.linalg.norm(uv[j,c]-label['uv'][c])) if valid else None,
                            inout_probability=float(probability[j,c]), inout_gt=label['inout'][c],
                            inout_valid=label['inout_valid'][c], head_visible=bool(inputs['head_valid'][j,c])))
                    predictions[source].append(dict(sample_id=sid, scene=row['scene'], source=source,
                        gaze_xyz=xyz[j].tolist(), coordinate_unit='raw_calibration_unit',
                        target_gt_xyz=target.tolist() if target is not None else None, target_gt_valid=target is not None,
                        distance_3d=float(np.linalg.norm(xyz[j]-target)) if target is not None else None,
                        angle_degrees=angle, views=views))
    destination = output / 'evaluation'
    destination.mkdir(exist_ok=True)
    for source, rows in predictions.items():
        with (destination / ('predictions_' + source + '.jsonl')).open('w') as handle:
            for row in rows:
                handle.write(json.dumps(row, allow_nan=False)+'\n')
    metrics = dict(test_scene='Kitchen', test_input_samples=len(records), prediction_failures=[],
        coordinate_unit='raw_calibration_unit', pseudo=metrics_for(predictions['pseudo'], 'raw_calibration_unit'),
        gt_2d_supervised=metrics_for(predictions['gt'], 'raw_calibration_unit'),
        scope_note='Single Kitchen fold; direct XYZ; frozen DINO; no gaze prior, eyes or depth inputs',
        projection_note='Training uses positive-depth stabilization; evaluation uses signed geometric projection, retaining behind-camera predictions in 2D metrics')
    atomic_json(destination / 'metrics.json', metrics)
    render_comparison(records, predictions, destination)
    comparison_report(output, predictions)
    render_history(output)
    return metrics


def comparison_report(output, current):
    target = output / 'evaluation'
    rows = []
    for source in ('pseudo', 'gt'):
        rows.append(dict(model='dino_xyz_v1', source=source, **metrics_for(current[source], 'raw_calibration_unit')))
    common_report = {}
    for version in ('v1', 'v2'):
        base = ROOT / ('outputs/compare_full_' + version + '/evaluation')
        for source in ('pseudo', 'gt'):
            path = base / ('predictions_' + source + '.jsonl')
            if not path.exists():
                continue
            old = read_jsonl(path)
            ids = {r['sample_id'] for r in current[source]} & {r['sample_id'] for r in old}
            a, b = [r for r in current[source] if r['sample_id'] in ids], [r for r in old if r['sample_id'] in ids]
            common_report[version+':'+source] = dict(common_samples=len(ids),
                new=metrics_for(a, 'raw_calibration_unit'), ray=metrics_for(b, 'raw_calibration_unit'))
            if len(ids) != len(current[source]):
                rows.append(dict(model='dino_xyz_matched_'+version, source=source, **metrics_for(a, 'raw_calibration_unit')))
            rows.append(dict(model='ray_'+version, source=source, **metrics_for(b, 'raw_calibration_unit')))
    atomic_json(target / 'architecture_comparison.json', dict(rows=rows, paired_common=common_report,
        note='Whole-strategy comparison; different loss, parameter counts and geometric priors, not a decoder-only ablation'))
    text = ['# Direct XYZ vs ray architecture', '',
        '| Model | Supervision | N | 3D raw units | 2D normalized | Angle deg | In/out AP |',
        '|---|---|---:|---:|---:|---:|---:|']
    for row in rows:
        def number(x): return 'NA' if x is None else format(x, '.5f')
        text.append('| '+ ' | '.join([row['model'], row['source'], str(row['predicted_samples']),
            number(row['distance_3d']['mean']), number(row['distance_2d_normalized']['mean']),
            number(row['angle_degrees_using_evaluation_gt_eye']['mean']), number(row['inout_ap'])])+' |')
    text += ['', '3D unit is NOT verified metres/cm. Original pseudo labels retain historical filtering.',
             'Training loss differs between architectures; new branch has no geometric depth or gaze prior.',
             'v2 comparisons use intersection samples; see architecture_comparison.json for matching new metrics.']
    (target / 'comparison.md').write_text('\n'.join(text)+'\n')


def render_history(output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for axis, source in zip(axes, ('pseudo', 'gt')):
        rows = json.loads((output / source / 'history.json').read_text())
        for split in ('train', 'val'):
            axis.plot([r['epoch'] for r in rows], [r[split]['loss'] for r in rows], label=split)
        axis.set_title(source); axis.set_xlabel('Epoch'); axis.set_ylabel('Own-source loss'); axis.legend()
    fig.tight_layout(); fig.savefig(output / 'evaluation/training_curves.png', dpi=150); plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('prepare-smoke', 'smoke', 'prepare', 'train', 'evaluate', 'refresh-comparison'))
    parser.add_argument('--source', choices=('pseudo', 'gt'), default='pseudo')
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.command.startswith('prepare'):
        result = prepare_inputs(ROOT, args.output, 8 if args.command=='prepare-smoke' else None)
        establish(args.output)
    elif args.command=='smoke':
        result = smoke(args.output)
    elif args.command=='train':
        result = train(args.output, args.source)
    elif args.command=='evaluate':
        result = evaluate(args.output)
    else:
        current = {s: read_jsonl(args.output / 'evaluation' / ('predictions_'+s+'.jsonl')) for s in ('pseudo', 'gt')}
        comparison_report(args.output, current); result = dict(status='complete')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
