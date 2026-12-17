"""Evaluate saved LOSO N025 best-loss weights without changing frozen experiments."""
import argparse
import datetime
import fcntl
import hashlib
import inspect
import json
import os
from pathlib import Path
import statistics as st

ROOT = Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project')
SOURCE = ROOT / 'outputs/gaze_noise400_loso_v1'
DEST = ROOT / 'outputs/gaze_noise400_loso_bestloss_20261025'
FOLDS = ['Commons', 'Kitchen', 'Lab', 'Shop']


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def checkpoint_audit():
    import torch
    records = []
    for fold in FOLDS:
        for seed in [42, 43]:
            base = SOURCE / fold / f'seed{seed}/C0400'
            history = read(base / 'history.json')
            expected = min(history, key=lambda x: x['val']['loss'])
            ck = torch.load(base / 'best_loss.pt', map_location='cpu', weights_only=True)
            assert ck['fold'] == fold and ck['seed'] == seed and ck['variant'] == 'C0400'
            assert ck['epoch'] == expected['epoch'] and ck['val_loss'] == expected['val']['loss']
            assert ck['protocol_sha256'] == digest(SOURCE / fold / 'protocol.json')
            assert all(torch.isfinite(x).all() for x in ck['state_dict'].values())
            # Every saved best-loss epoch was reached before the first 10-epoch
            # loss-patience stop would have occurred on this training trajectory.
            best = float('inf'); bad = 0; stop = None
            for x in history:
                value = x['val']['loss']
                bad = 0 if value < best else bad + 1
                best = min(best, value)
                if bad >= 10:
                    stop = x['epoch']
                    break
            assert stop is None or ck['epoch'] <= stop
            records.append(dict(fold=fold, seed=seed, epoch=ck['epoch'], val_loss=ck['val_loss'],
                                checkpoint=str(base / 'best_loss.pt'), checkpoint_sha256=digest(base / 'best_loss.pt'),
                                protocol_sha256=ck['protocol_sha256'], history_sha256=digest(base / 'history.json'),
                                original_metric_tag=ck['checkpoint_metric'], hypothetical_loss_patience_stop=stop,
                                best3d_epoch=read(base / 'evaluation/metrics.json')['epoch']))
    save(DEST / 'checkpoint_audit.json', dict(status='passed', records=records))
    print('ALL_BESTLOSS_CHECKPOINTS_VERIFIED', json.dumps(records), flush=True)


def cpu_replay_check(run, fold, seed, out):
    import numpy as np
    import torch
    source_dir = run.run_dir(fold, 'C0400', seed)
    checkpoint = torch.load(source_dir / 'best_3d.pt', map_location='cpu', weights_only=True)
    model, _, _ = run.build_model('C0400', seed)
    model.load_state_dict(checkpoint['state_dict']); model.eval()
    rows = [r for r in run.inp.rows() if r['split'] == 'test']
    data = run.Dataset(rows, fold, 'C0400')
    indices = data.usable_indices()
    references = {r['sample_id']: r for r in run.read_jsonl(source_dir / 'evaluation/predictions_global_mean.jsonl')}
    errors = []; probability_errors = []; checked = []; cpu_distances = []; original_distances = []
    labels = {r['sample_id']: r for r in run.read_jsonl(run.ds.V2 / 'evaluation_only.jsonl')}
    with torch.no_grad():
        for start in range(0, len(indices), 8):
            selected = indices[start:start + 8]
            x, _, ids = data.batch(selected, 'cpu')
            p = model(x)
            decoded = run.decode_prediction(p, x, 'global_mean', gamma=model.gate_gamma)
            for i, sid in enumerate(ids):
                xyz = decoded['gaze_xyz_m'][i].numpy()
                expected = np.asarray(references[sid]['gaze_xyz'])
                error = float(np.linalg.norm(xyz - expected))
                with np.load(source_dir / 'evaluation/probabilities' / (sid.replace('/', '__') + '.npz')) as z:
                    mask = x['query_mask'][i].numpy()
                    probs = p['probabilities'][i].numpy()[mask]
                    probability_errors.append(float(np.max(np.abs(probs - z['probabilities']))))
                errors.append(error); checked.append(sid)
                target = run.ds.valid_point(labels.get(sid, {}).get('target_3d', {}))
                if target is not None:
                    cpu_distances.append(float(np.linalg.norm(xyz - target)))
                    original_distances.append(references[sid]['distance_3d'])
    record = dict(status='passed', sample_ids=checked, reference_checkpoint='best_3d.pt',
                  max_xyz_difference_cm=max(errors), mean_xyz_difference_cm=st.mean(errors),
                  max_probability_difference=max(probability_errors),
                  cpu_3d_cm=st.mean(cpu_distances), original_gpu_3d_cm=st.mean(original_distances),
                  mean_metric_difference_cm=abs(st.mean(cpu_distances)-st.mean(original_distances)),
                  acceptance=dict(max_xyz_difference_cm=.5, mean_xyz_difference_cm=.05,
                                  mean_metric_difference_cm=.02, max_probability_difference=.01),
                  note='Full test-set numerical replay; aggregate agreement is checked, not bitwise identity')
    checks = {k: record[k] <= threshold for k, threshold in record['acceptance'].items()}
    record['status'] = 'passed' if all(checks.values()) else 'failed'
    record['checks'] = checks
    save(out / 'cpu_gpu_replay_check.json', record)
    assert all(checks.values()), {k: record[k] for k, passed in checks.items() if not passed}
    print('CPU_GPU_REPLAY_PASSED', fold, seed, json.dumps({k: v for k, v in record.items() if k != 'sample_ids'}), flush=True)


def adapted_evaluate(run, out):
    source = inspect.getsource(run.evaluate)
    # Exact, counted changes make this an auditable selection/device adapter.
    changes = [
        ("out=d/'evaluation';out.mkdir(parents=True,exist_ok=True)",
         "out=EVALUATION_OUT;out.mkdir(parents=True,exist_ok=True)", 1),
        ("d/'best_3d.pt'", "d/'best_loss.pt'", 1),
        ("expected=min(history,key=lambda h:h['val']['distance_3d_cm'])",
         "expected=min(history,key=lambda h:h['val']['loss'])", 1),
        ("assert c['epoch']==expected['epoch'] and c['val_distance_3d_cm']==expected['val']['distance_3d_cm']",
         "assert c['epoch']==expected['epoch'] and c['val_loss']==expected['val']['loss']", 1),
        ('.cuda()', ".to('cpu')", 2),
        ("data.batch(idx,'cuda')", "data.batch(idx,'cpu')", 1),
        ("device='cuda'", "device='cpu'", 1),
        ("selected_checkpoint='best_3d.pt',checkpoint_metric=selection.METRIC",
         "selected_checkpoint='best_loss.pt',checkpoint_metric='validation_total_loss'", 1),
        ("print('MIX400_3D_EVALUATED'", "print('LN400_BESTLOSS_EVALUATED'", 1),
    ]
    for old, new, count in changes:
        assert source.count(old) == count, (old, source.count(old), count)
        source = source.replace(old, new)
    assert 'cuda' not in source, 'CPU evaluator retains CUDA-specific operations'
    generated = out.parent / 'effective_evaluate.py'
    generated.parent.mkdir(parents=True, exist_ok=True)
    generated.write_text(source)
    namespace = dict(run.__dict__, EVALUATION_OUT=out)
    exec(compile(source, str(generated), 'exec'), namespace)
    return namespace['evaluate']


def evaluate_fold(fold):
    os.environ['MVGT_LOSO_FOLD'] = fold
    from experiments.gaze_noise400_loso_v1 import worker
    import torch
    torch.set_num_threads(2)
    run = worker.bind(); run.inp.verify()
    assert os.environ.get('SLURMD_NODENAME') in ['gpu03', 'gpu07']
    for seed in [42, 43]:
        out = DEST / fold / f'seed{seed}'
        out.mkdir(parents=True, exist_ok=True)
        with (out / 'evaluation.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if (out / 'completed.json').exists():
                assert read(out / 'completed.json')['status'] == 'complete'
                continue
            source_dir = run.run_dir(fold, 'C0400', seed)
            protected = [source_dir / name for name in ['best_loss.pt', 'best_3d.pt', 'history.json', 'evaluation/metrics.json']]
            before = {str(p): digest(p) for p in protected}
            cpu_replay_check(run, fold, seed, out)
            evaluate = adapted_evaluate(run, out / 'evaluation')
            evaluate(fold, 'C0400', seed)
            assert before == {str(p): digest(p) for p in protected}
            metric = read(out / 'evaluation/metrics.json')
            reference = read(source_dir / 'evaluation/metrics.json')
            expected = min(read(source_dir / 'history.json'), key=lambda x: x['val']['loss'])
            assert metric['selected_checkpoint'] == 'best_loss.pt' and metric['epoch'] == expected['epoch']
            assert metric['test_samples'] == reference['test_samples']
            for decoder in ['global_mean', 'argmax', 'local_mean']:
                assert metric['metrics'][decoder]['distance_3d']['n'] == reference['metrics'][decoder]['distance_3d']['n']
            metric.update(evaluation_device='cpu', source_checkpoint_sha256=before[str(source_dir / 'best_loss.pt')],
                          evaluation_adapter_sha256=digest(Path(__file__)), original_training_early_stop='validation_3d_patience10',
                          selection_scope='minimum validation total loss among all saved training epochs; earliest tie')
            save(out / 'evaluation/metrics.json', metric)
            save(out / 'completed.json', dict(status='complete', fold=fold, seed=seed,
                  job_id=os.environ['SLURM_JOB_ID'], node=os.environ['SLURMD_NODENAME'], device='cpu',
                  completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), protected_files=before))
            print('FOLD_SEED_COMPLETE', fold, seed, metric['metrics']['global_mean']['distance_3d']['mean'], flush=True)


def aggregate():
    rows = []
    for fold in FOLDS:
        for seed in [42, 43]:
            out = DEST / fold / f'seed{seed}'
            assert read(out / 'completed.json')['status'] == 'complete'
            m = read(out / 'evaluation/metrics.json')
            old = read(SOURCE / fold / f'seed{seed}/C0400/evaluation/metrics.json')
            historical = read(ROOT / 'outputs/gaze_visibility_count_v1' / fold / f'seed{seed}/C0400/evaluation/metrics.json')
            p = m['metrics']['global_mean']
            rows.append(dict(fold=fold, seed=seed, selected_epoch=m['epoch'], val_loss=m['val_loss'],
                             distance_3d_cm=p['distance_3d']['mean'], distance_2d=p['distance_2d_normalized']['mean'],
                             angle_gt_eye=p['angle_degrees_using_evaluation_gt_eye']['mean'], inout_ap=p['inout_ap'],
                             best3d_cm=old['metrics']['global_mean']['distance_3d']['mean'],
                             historical_no_noise_cm=historical['metrics']['global_mean']['distance_3d']['mean'],
                             test_samples=m['test_samples'], metric_3d_samples=p['distance_3d']['n']))
    keys = ['distance_3d_cm', 'distance_2d', 'angle_gt_eye', 'inout_ap', 'best3d_cm', 'historical_no_noise_cm']
    macro = [{**dict(seed=s), **{k: st.mean(r[k] for r in rows if r['seed'] == s) for k in keys}} for s in [42, 43]]
    summary = {k: dict(mean=st.mean(r[k] for r in macro), std_population=st.pstdev(r[k] for r in macro)) for k in keys}
    value = dict(status='complete', selection='validation_total_loss', checkpoint='best_loss.pt', per_fold_seed=rows,
                 seed_macro=macro, primary=summary,
                 note='Same completed N025 training trajectories; checkpoint selection only. Original early stopping used validation 3D. Saved best-loss epochs precede hypothetical loss-patience stopping.')
    save(DEST / 'summary.json', value)
    lines = ['# LN400 跨场景：best_loss checkpoint 重新评估', '',
             '四折等权宏平均，然后双seed均值/总体标准差。使用已有权重，无重新训练；CPU推理已与原GPU预测核对。', '',
             '|留出场景|seed|best_loss轮数|best_loss 3D/cm|best_3d 3D/cm|无噪声旧版 3D/cm|',
             '|---|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f"|{r['fold']}|{r['seed']}|{r['selected_epoch']}|{r['distance_3d_cm']:.3f}|{r['best3d_cm']:.3f}|{r['historical_no_noise_cm']:.3f}|")
    lines += ['', '## 四折双seed汇总', '']
    for k, v in summary.items(): lines.append(f"- {k}: {v['mean']:.6f} ± {v['std_population']:.6f}")
    lines += ['', value['note'], '']
    (DEST / 'report.md').write_text('\n'.join(lines))
    print('BESTLOSS_REPORT', json.dumps(value), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['audit', 'evaluate', 'aggregate'])
    parser.add_argument('--fold', choices=FOLDS)
    args = parser.parse_args()
    if args.stage == 'audit': checkpoint_audit()
    elif args.stage == 'aggregate': aggregate()
    else:
        assert args.fold is not None
        evaluate_fold(args.fold)
