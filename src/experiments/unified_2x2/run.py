"""Unified 2x2: {pseudo-supervision, GT3D KL} x {8:1:1 mixed, 4-fold leave-one-scene}.

One protocol for every cell: original public Gaze-LLE teacher pseudo labels
(BCE in/out in all cells; spatial KL target varies), GaT direction, DINOv2
ViT-L features + DA3 depth aligned by median valid depth in the head box
(inputs_bbox_depth_v1 cache), 5x5 rays x 48 depths, paper-v2 CNN scorer with
soft occlusion, detected binocular eye / head-box fallback. Checkpoint = minimum
validation loss of the cell's own objective (10*KL + BCE); patience 10 on that
loss; max 100 epochs. Old code is imported read-only, never modified.
"""
import argparse
import fcntl
import hashlib
import json
import math
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from experiments.selfmvgte_paper_v2.model import Decoder, loss
from experiments.selfmvgte_paper_v2.common import ROOT, atomic, digest
from experiments.selfmvgte_reproduce_v1 import loso_inputs as inputs
from experiments.selfmvgte_reproduce_v1.loso_protocol import prohibit_gaze_GT
from experiments.selfmvgte_reproduce_v1.splits import SCENES

OUT = ROOT/'experiments/unified_2x2'
SEEDS = [42, 43]
GT_PATH = ROOT/'outputs/mvgt_preprocessed_full_v2/evaluation_only.jsonl'
MIXED_MANIFEST = ROOT/'outputs/mvgt_mixed_split_v1/mixed/manifest.jsonl'
MIXED_HASH = '7fd5705876fe361f121b247990bf8d5d2f34e0cf862767349f154d135b245986'
LOSO_PSEUDO = ROOT/'outputs/selfmvgte_reproduce_v1/original_teacher_loso_v1'
SETTINGS = ['mixed', 'loso']
SUPERVISION = ['pseudo', 'gt3d']
POLICY = dict(
    table='{pseudo-supervision, GT3D KL} x {8:1:1 mixed split, 4-fold leave-one-scene}',
    teacher='original public Gaze-LLE DINOv2 ViT-L GF+VAT; no GaT-token teacher',
    geometry=inputs.POLICY,
    backbone='frozen 1024-channel DINOv2 ViT-L features, 448x448',
    scorer='paper-v2 Decoder: depth6->64->64, pooled2112->256->256->1, soft occlusion sigmoid((delta+.05)/.15)',
    pseudo_target='Eq14-17 teacher ROI target (paper_v2.model targets mode=pseudo)',
    gt3d_target='normalized exp(-|q-target|^2/(2*(.05*scene_scale)^2)) over supported candidates (paper_v2.model targets mode=gt3d); GT target from evaluation_only.jsonl target_3d (cm->m), train/val only',
    bce='teacher soft in/out labels on head-visible views in both supervisions',
    loss='10*KL + BCE',
    checkpoint='minimum validation loss of the same objective; earliest tie; patience10 on that loss; max100 epochs',
    optimizer=dict(name='Adam', lr=1e-4, batch_size=8),
    seeds=SEEDS,
    mixed_split=dict(manifest_sha256=MIXED_HASH, counts=dict(train=1720, val=215, test=215)),
    loso_split='selfmvgte_reproduce_v1/loso manifests (subject-hash validation per training scene)',
    loso_pseudo='reused from selfmvgte_reproduce_v1/original_teacher_loso_v1 (same protocol, 8 runs)',
    metrics='selfmvgte_reproduce_v1.metrics.evaluate (original distorted 2D plane, no clipping); mixed=pooled test set per seed; loso=4-fold equal-weight macro per seed; mean/population std over seeds',
    allowed_nodes=['gpu03', 'gpu07'])


def source_hashes():
    base = ROOT/'src'
    rel = ['experiments/unified_2x2/run.py', 'experiments/selfmvgte_paper_v2/model.py', 'experiments/selfmvgte_paper_v2/common.py',
           'experiments/selfmvgte_reproduce_v1/loso_inputs.py', 'experiments/selfmvgte_reproduce_v1/loso_protocol.py',
           'experiments/selfmvgte_reproduce_v1/metrics.py', 'experiments/selfmvgte_reproduce_v1/splits.py',
           'cvgte/model.py', 'cvgte/geometry.py', 'cvgte/preprocess.py']
    return {r: digest(base/r) for r in rel}


def protocol():
    return dict(policy=POLICY, sources=source_hashes(), input_prepared_sha256=digest(inputs.OUT/'prepared.json'),
                input_audit_sha256=digest(inputs.OUT/'audit.json'), mixed_manifest_sha256=digest(MIXED_MANIFEST),
                loso_manifests={f: digest(inputs.BASE/'loso'/f/'manifest.jsonl') for f in SCENES},
                gt_sha256=digest(GT_PATH))


def freeze():
    inputs.verify()
    p = protocol(); path = OUT/'protocol.json'
    assert p['mixed_manifest_sha256'] == MIXED_HASH
    if path.exists():
        assert json.loads(path.read_text()) == p, 'frozen unified protocol changed'
    else:
        for rel in p['sources']:
            dest = OUT/'source_snapshot'/rel; dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT/'src'/rel, dest)
        atomic(path, p)
    return p


def verify():
    assert json.loads((OUT/'protocol.json').read_text()) == protocol(), 'unified protocol drift'
    inputs.verify()


def rows_for(setting, fold, split):
    """Rows always come from the LOSO input manifest (raw views, same 2150 ids)."""
    base = [json.loads(x) for x in (inputs.BASE/'loso/Commons/manifest.jsonl').read_text().splitlines()]
    if setting == 'loso':
        p = inputs.BASE/'loso'/fold/'manifest.jsonl'
        return [r for r in map(json.loads, p.read_text().splitlines()) if r['split'] == split]
    assert digest(MIXED_MANIFEST) == MIXED_HASH
    mixed = {r['sample_id']: r['split'] for r in map(json.loads, MIXED_MANIFEST.read_text().splitlines())}
    assert set(mixed) == {r['sample_id'] for r in base}
    return [dict(r, split=mixed[r['sample_id']]) for r in base if mixed[r['sample_id']] == split]


def gt_targets(ids):
    out = {}
    for line in GT_PATH.read_text().splitlines():
        r = json.loads(line)
        if r['sample_id'] not in ids: continue
        t = r['target_3d']; ok = bool(t.get('valid')) and t.get('xyz_m') is not None and np.isfinite(t['xyz_m']).all()
        out[r['sample_id']] = (np.asarray(t['xyz_m'] if ok else [0., 0., 0.], np.float32)*.01, ok)
    assert set(out) == set(ids)
    return out


class Dataset:
    def __init__(self, setting, fold, split, seed, supervision, evaluation=False):
        assert split != 'test' or evaluation
        self.rows = rows_for(setting, fold, split)
        self.seed, self.supervision = seed, supervision
        self.epoch = 0; self.jitter = False
        self.gt = gt_targets({r['sample_id'] for r in self.rows}) if supervision == 'gt3d' and split != 'test' else None

    def batch(self, indices, device='cuda'):
        xs, ys, ids = [], [], []
        for i in indices:
            row = self.rows[int(i)]; sid = row['sample_id']; a = inputs.geometry(sid)
            x = {k: a[k].astype(np.float32) for k in ['K', 'RT', 'image_hw', 'scene_scale_m', 'depth_m']}
            x['semantic'] = inputs.features(row['feature_cache_path'])
            x['query_xyz_m'] = inputs.queries(a, sid, self.seed, self.epoch, self.jitter)
            y = {k: np.asarray(a[k], dtype=bool if k.endswith('valid') else np.float32)
                 for k in ['pseudo_uv', 'pseudo_location_valid', 'pseudo_inout', 'pseudo_inout_valid']}
            if self.gt is not None:
                t, ok = self.gt[sid]; y['target_xyz'] = t; y['target_valid'] = np.asarray(ok)
            xs.append(x); ys.append(y); ids.append(sid)
        return ({k: torch.from_numpy(np.stack([x[k] for x in xs])).to(device) for k in xs[0]},
                {k: torch.from_numpy(np.stack([y[k] for y in ys])).to(device) for k in ys[0]}, ids)


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def state_hash(model):
    h = hashlib.sha256()
    for k, v in model.state_dict().items():
        h.update(k.encode()); h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def save(path, content):
    tmp = path.with_suffix('.pt.tmp'); torch.save(content, tmp); tmp.replace(path)


def epoch(model, data, order, mode, optimizer=None, collect=False):
    model.train(optimizer is not None)
    sums = dict(kl=0., bce=0., spatial=0, views=0, samples=0); predictions = {}
    for start in range(0, len(order), 8):
        x, y, ids = data.batch(order[start:start+8])
        with torch.set_grad_enabled(optimizer is not None):
            p = model(x)
            if collect:  # test: objective not needed; never touch test GT here
                value, detail = loss(p, x, y, 'pseudo')
            else:
                value, detail = loss(p, x, y, mode)
            assert torch.isfinite(value), ('nonfinite_loss', ids)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                if detail['supervised_samples']:
                    value.backward()
                    assert all(a.grad is None or torch.isfinite(a.grad).all() for a in model.parameters())
                    optimizer.step()
        sums['kl'] += detail['kl']*detail['spatial_samples']; sums['bce'] += detail['inout_bce']*detail['inout_views']
        sums['spatial'] += detail['spatial_samples']; sums['views'] += detail['inout_views']; sums['samples'] += len(ids)
        if collect:
            for i, sid in enumerate(ids):
                predictions[sid] = dict(gaze_xyz_m=p['gaze_xyz_m'][i].cpu().tolist(),
                    estimated_eye_xyz_m=inputs.geometry(sid)['eye_xyz_m'].tolist(),
                    reprojected_uv_undistorted=p['reprojected_uv'][i].cpu().tolist(),
                    inout_probability=p['inout_probability'][i].cpu().tolist())
    kl = sums['kl']/max(1, sums['spatial']); bce = sums['bce']/max(1, sums['views'])
    return dict(loss=10*kl+bce, kl=kl, inout_bce=bce, samples=sums['samples'], spatial_samples=sums['spatial'],
                inout_views=sums['views']), predictions


def run_dir(setting, supervision, fold, seed):
    return OUT/'runs'/f'{setting}_{supervision}'/(fold if setting == 'loso' else 'mixed')/f'seed{seed}'


def preflight():
    freeze(); verify(); seed_all(17); records = []
    counts = {s: len(rows_for('mixed', None, s)) for s in ['train', 'val', 'test']}
    assert counts == dict(train=1720, val=215, test=215), counts
    # GT3D targets equal the old mixed labels_train/labels_val target_xyz.
    for split in ['train', 'val']:
        old = {r['sample_id']: r for r in map(json.loads, (MIXED_MANIFEST.parent/f'labels_{split}.jsonl').read_text().splitlines())}
        new = gt_targets(set(old))
        for sid, r in old.items():
            assert bool(r['target_valid']) == new[sid][1]
            if new[sid][1]: assert np.allclose(np.asarray(r['target_xyz'])*.01, new[sid][0], atol=1e-5)
    for fold in SCENES:
        ids = {s: {r['sample_id'] for r in rows_for('loso', fold, s)} for s in ['train', 'val', 'test']}
        assert not ids['train'] & ids['test'] and not ids['val'] & ids['test'] and not ids['train'] & ids['val']
    for setting, supervision, fold in [('mixed', 'pseudo', None), ('mixed', 'gt3d', None)] + [('loso', 'gt3d', f) for f in SCENES]:
        d = Dataset(setting, fold, 'train', 42, supervision)
        model = Decoder().cuda(); x, y, ids = d.batch(np.arange(8))
        with torch.no_grad(): v0, det = loss(model(x), x, y, supervision)
        assert torch.isfinite(v0) and det['spatial_samples'] > 0
        opt = torch.optim.Adam(model.parameters(), lr=1e-4)
        for _ in range(8):
            opt.zero_grad(set_to_none=True); v, _ = loss(model(x), x, y, supervision); v.backward(); opt.step()
        with torch.no_grad(): v1, _ = loss(model(x), x, y, supervision)
        assert float(v1) < float(v0), (setting, supervision, fold, float(v0), float(v1))
        records.append(dict(setting=setting, supervision=supervision, fold=fold, loss_before=float(v0), loss_after=float(v1)))
        del model, opt, x, y; torch.cuda.empty_cache()
    from experiments.selfmvgte_reproduce_v1.metrics import self_check
    self_check()
    # Reused LOSO pseudo runs: same input protocol and best-loss checkpoints.
    lp = json.loads((LOSO_PSEUDO/'protocol.json').read_text())
    assert lp['policy']['geometry'] == inputs.POLICY and lp['input_prepared_sha256'] == digest(inputs.OUT/'prepared.json')
    reused = []
    for fold in SCENES:
        for seed in SEEDS:
            dd = LOSO_PSEUDO/fold/f'seed{seed}'; e = json.loads((dd/'evaluation.json').read_text())
            assert e['checkpoint'] == 'best_loss.pt' and e['checkpoint_sha256'] == digest(dd/'best_loss.pt')
            reused.append(dict(fold=fold, seed=seed, epoch=e['epoch'], checkpoint_sha256=e['checkpoint_sha256']))
    atomic(OUT/'preflight.json', dict(status='passed', protocol_sha256=digest(OUT/'protocol.json'), mixed_counts=counts,
                                      tests=records, reused_loso_pseudo=reused))
    print('UNIFIED_PREFLIGHT_PASSED', flush=True)


def train(setting, supervision, fold, seed):
    # verify() is called by the caller before any GT I/O guard is installed.
    pf = json.loads((OUT/'preflight.json').read_text()); proto = digest(OUT/'protocol.json')
    assert pf['status'] == 'passed' and pf['protocol_sha256'] == proto
    d = run_dir(setting, supervision, fold, seed); d.mkdir(parents=True, exist_ok=True)
    if (d/'training_complete.json').exists(): return
    seed_all(seed); model = Decoder(); initial = state_hash(model); model = model.cuda()
    config = dict(setting=setting, supervision=supervision, fold=fold, seed=seed, protocol_sha256=proto,
                  initial_state_sha256=initial, selection='minimum validation loss (10KL+BCE), earliest tie')
    if (d/'config.json').exists(): assert json.loads((d/'config.json').read_text()) == config
    else: atomic(d/'config.json', config)
    td = Dataset(setting, fold, 'train', seed, supervision); vd = Dataset(setting, fold, 'val', seed, supervision)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    history = []; first = 1; best = math.inf; bad = 0; elapsed = 0.
    if (d/'last.pt').exists():
        ck = torch.load(d/'last.pt', map_location='cpu', weights_only=False); assert ck['config'] == config
        model.load_state_dict(ck['state_dict']); optimizer.load_state_dict(ck['optimizer'])
        history = ck['history']; first = ck['epoch']+1; best = ck['best']; bad = ck['bad']; elapsed = history[-1]['seconds']
        torch.set_rng_state(ck['cpu_rng']); torch.cuda.set_rng_state_all(ck['cuda_rng'])
        np.random.set_state(ck['numpy_rng']); random.setstate(ck['python_rng']); del ck
    else:
        val, _ = epoch(model, vd, np.arange(len(vd.rows)), supervision); atomic(d/'initial_validation.json', val)
    started = time.time()
    for e in range(first, 101):
        if bad >= 10: break
        td.epoch = e; td.jitter = True
        order = np.random.default_rng(seed+e).permutation(len(td.rows))
        torch.cuda.synchronize(); t = time.perf_counter()
        training, _ = epoch(model, td, order, supervision, optimizer)
        torch.cuda.synchronize(); train_s = time.perf_counter()-t; t = time.perf_counter()
        validation, _ = epoch(model, vd, np.arange(len(vd.rows)), supervision)
        torch.cuda.synchronize(); val_s = time.perf_counter()-t
        improved = validation['loss'] < best; best = min(best, validation['loss']); bad = 0 if improved else bad+1
        record = dict(epoch=e, train=training, val=validation, improved=improved, patience_used=bad, train_seconds=train_s,
                      val_seconds=val_s, seconds=elapsed+time.time()-started, order_sha256=hashlib.sha256(order.tobytes()).hexdigest())
        history.append(record)
        ck = dict(config=config, epoch=e, state_dict=model.state_dict(), validation=validation)
        if improved: save(d/'best_loss.pt', ck)
        save(d/'last.pt', dict(ck, optimizer=optimizer.state_dict(), history=history, best=best, bad=bad,
             cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all(), numpy_rng=np.random.get_state(), python_rng=random.getstate()))
        atomic(d/'history.json', history); atomic(d/'progress.json', record)
        print('UNI_EPOCH', setting, supervision, fold, seed, json.dumps(record), flush=True)
    selected = min(history, key=lambda r: r['val']['loss'])
    ck = torch.load(d/'best_loss.pt', map_location='cpu', weights_only=False)
    assert ck['epoch'] == selected['epoch']
    atomic(d/'training_complete.json', dict(status='complete', epochs=len(history), selected_epoch=ck['epoch'],
           checkpoint_sha256=digest(d/'best_loss.pt'), protocol_sha256=proto,
           stop_reason='validation_loss_patience10' if bad >= 10 else 'max100'))


def evaluate(setting, supervision, fold, seed):
    verify(); d = run_dir(setting, supervision, fold, seed)
    c = json.loads((d/'training_complete.json').read_text())
    assert c['status'] == 'complete' and c['checkpoint_sha256'] == digest(d/'best_loss.pt')
    if (d/'evaluation.json').exists():
        assert json.loads((d/'evaluation.json').read_text())['checkpoint_sha256'] == c['checkpoint_sha256']; return
    ck = torch.load(d/'best_loss.pt', map_location='cpu', weights_only=False)
    model = Decoder().cuda(); model.load_state_dict(ck['state_dict']); model.eval()
    test = Dataset(setting, fold, 'test', seed, supervision, evaluation=True)
    with prohibit_gaze_GT():
        _, pred = epoch(model, test, np.arange(len(test.rows)), supervision, collect=True)
    gt = {r['sample_id']: r for r in map(json.loads, GT_PATH.read_text().splitlines())}
    from experiments.selfmvgte_reproduce_v1.metrics import evaluate as score
    result = score(test.rows, pred, gt)
    atomic(d/'predictions.json', pred); atomic(d/'scored_predictions.json', result.pop('predictions'))
    result.update(status='complete', setting=setting, supervision=supervision, fold=fold, seed=seed, checkpoint='best_loss.pt',
                  epoch=ck['epoch'], checkpoint_sha256=digest(d/'best_loss.pt'), protocol_sha256=digest(OUT/'protocol.json'),
                  validation=ck['validation'])
    atomic(d/'evaluation.json', result)
    print('UNI_EVALUATION', setting, supervision, fold, seed, json.dumps(result['pooled']), flush=True)


KEYS = ['distance_3d_cm', 'distance_2d', 'inout_ap', 'angular_error_degrees', 'distance_2d_head_visible', 'inout_ap_head_visible']


def report():
    cells = {}; missing = []; runs = []
    for setting in SETTINGS:
        for supervision in SUPERVISION:
            per_seed = []
            for seed in SEEDS:
                if setting == 'mixed':
                    p = run_dir(setting, supervision, None, seed)/'evaluation.json'
                    if not p.exists(): missing.append(f'{setting}_{supervision}_s{seed}'); continue
                    e = json.loads(p.read_text()); m = e['pooled']
                    runs.append(dict(setting=setting, supervision=supervision, fold='mixed', seed=seed, epoch=e['epoch'], **{k: m[k] for k in KEYS}))
                    per_seed.append({k: m[k] for k in KEYS})
                else:
                    folds = []
                    for fold in SCENES:
                        p = (LOSO_PSEUDO/fold/f'seed{seed}' if supervision == 'pseudo' else run_dir(setting, supervision, fold, seed))/'evaluation.json'
                        if not p.exists(): missing.append(f'{setting}_{supervision}_{fold}_s{seed}'); continue
                        e = json.loads(p.read_text()); m = e['pooled']; folds.append(m)
                        runs.append(dict(setting=setting, supervision=supervision, fold=fold, seed=seed, epoch=e['epoch'], **{k: m[k] for k in KEYS}))
                    if len(folds) == 4: per_seed.append({k: float(np.mean([f[k] for f in folds])) for k in KEYS})
            if len(per_seed) == len(SEEDS):
                cells[f'{setting}_{supervision}'] = {k: dict(mean=float(np.mean([s[k] for s in per_seed])), std=float(np.std([s[k] for s in per_seed]))) for k in KEYS}
    result = dict(status='complete' if not missing else 'partial', missing=missing, cells=cells, runs=runs)
    atomic(OUT/'summary.json', result)
    old = {'mixed_pseudo': '83.01 ± 1.01 (P01: best-3D ckpt, eye-depth DA3 scale)', 'mixed_gt3d': '63.34 ± 0.36 (P02: best-3D ckpt, eye-depth DA3 scale)',
           'loso_pseudo': '85.79 ± 1.20 (same protocol; reused)', 'loso_gt3d': 'never run with this module'}
    f = lambda c, k, n=2: (f"{cells[c][k]['mean']:.{n}f} ± {cells[c][k]['std']:.{n}f}" if c in cells else 'pending')
    L = ['# Unified 2x2 Self-MVGTE reproduction', '',
         f"Status: {result['status']}" + (f" (missing: {', '.join(missing)})" if missing else ''), '',
         'Protocol for every cell: original public Gaze-LLE teacher, no GaT-token, GaT gaze direction, DINOv2 ViT-L + DA3 depth '
         '(scale = median valid depth inside head box), 5x5 square rays x 48 depths = 1200 candidates, reconstructed CNN scorer + soft '
         'occlusion, binocular eye with head-box fallback; checkpoint = best validation loss (10·KL + BCE of the cell\'s own objective; '
         'patience 10). Seeds 42/43. mean ± population std over seeds; 4-fold = equal-weight macro over 4 held-out scenes per seed.', '',
         '## 3D error (cm), lower is better', '', '| Supervision | 8:1:1 mixed | 4-fold leave-one-scene |', '|---|---:|---:|',
         f"| Pseudo-supervision (paper) | {f('mixed_pseudo','distance_3d_cm')} | {f('loso_pseudo','distance_3d_cm')} |",
         f"| GT3D KL | {f('mixed_gt3d','distance_3d_cm')} | {f('loso_gt3d','distance_3d_cm')} |", '',
         '## All metrics', '', '| Cell | 3D cm | 2D (all views) | AP (all views) | Angle ° | 2D head-visible | AP head-visible |', '|---|---:|---:|---:|---:|---:|---:|']
    for c in ['mixed_pseudo', 'mixed_gt3d', 'loso_pseudo', 'loso_gt3d']:
        L.append(f"| {c} | {f(c,'distance_3d_cm')} | {f(c,'distance_2d',4)} | {f(c,'inout_ap',4)} | {f(c,'angular_error_degrees')} | {f(c,'distance_2d_head_visible',4)} | {f(c,'inout_ap_head_visible',4)} |")
    L += ['', '## Comparison with earlier numbers (3D cm)', '', '| Cell | Unified | Earlier |', '|---|---:|---|']
    for c in old: L.append(f"| {c} | {f(c,'distance_3d_cm')} | {old[c]} |")
    L += ['', 'Earlier P01/P02 2D/AP used the paper_v2 evaluator; unified numbers all use selfmvgte_reproduce_v1/metrics.py '
          '(original distorted image plane, no clipping), so only 3D is directly comparable with the earlier rows.', '',
          '## Per run', '', '| Setting | Supervision | Fold | Seed | Sel. epoch | 3D cm | 2D | AP |', '|---|---|---|---:|---:|---:|---:|---:|']
    for r in runs:
        L.append(f"| {r['setting']} | {r['supervision']} | {r['fold']} | {r['seed']} | {r['epoch']} | {r['distance_3d_cm']:.2f} | {r['distance_2d']:.4f} | {r['inout_ap']:.4f} |")
    (OUT/'RESULTS.md').write_text('\n'.join(L)+'\n')
    print('UNIFIED_REPORT', json.dumps(cells), flush=True)


if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('stage', choices=['preflight', 'task', 'evaluate', 'report'])
    a.add_argument('--setting', choices=SETTINGS); a.add_argument('--supervision', choices=SUPERVISION)
    a.add_argument('--fold', choices=SCENES); a.add_argument('--seed', type=int, choices=SEEDS)
    args = a.parse_args(); torch.set_num_threads(2)
    if args.stage == 'preflight': preflight()
    elif args.stage == 'report': report()
    else:
        assert args.setting and args.supervision and args.seed and (args.setting == 'mixed') == (args.fold is None)
        d = run_dir(args.setting, args.supervision, args.fold, args.seed); d.mkdir(parents=True, exist_ok=True)
        with (d/'task.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.stage == 'task':
                verify()
                if args.supervision == 'pseudo':
                    with prohibit_gaze_GT(): train(args.setting, args.supervision, args.fold, args.seed)
                else:
                    train(args.setting, args.supervision, args.fold, args.seed)
            evaluate(args.setting, args.supervision, args.fold, args.seed)
