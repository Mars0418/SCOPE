"""4-fold pseudo-supervision retrain tracking two checkpoint rules in one run.

Identical training to the unified protocol (run.py Dataset/epoch, pseudo loss only
for gradients). Each epoch additionally computes validation 3D error (GT read for
the validation split only, never used in the loss). Saves best_loss.pt (min val
pseudo loss) and best_3d.pt (min val 3D error), earliest ties; stops only when
BOTH patience-10 counters are exhausted (max 100). Test set evaluated for both
checkpoints with selfmvgte_reproduce_v1.metrics.evaluate.
"""
import argparse, fcntl, hashlib, json, math, random, time
import numpy as np
import torch
from experiments.selfmvgte_paper_v2.model import Decoder
from experiments.selfmvgte_paper_v2.common import ROOT, atomic, digest
from experiments.selfmvgte_reproduce_v1.splits import SCENES
from experiments.selfmvgte_reproduce_v1.loso_protocol import prohibit_gaze_GT
from . import run as U

OUT = U.OUT/'runs_dualsel'/'loso_pseudo'
LOSO_OLD = U.LOSO_PSEUDO


def val_3d(model, data, gt):
    model.eval(); errs = []
    with torch.no_grad():
        for s in range(0, len(data.rows), 8):
            x, y, ids = data.batch(np.arange(s, min(s+8, len(data.rows))))
            p = model(x)
            for i, sid in enumerate(ids):
                t, ok = gt[sid]
                if ok: errs.append(float(np.linalg.norm(p['gaze_xyz_m'][i].cpu().numpy()-t)*100))
    return float(np.mean(errs)), len(errs)


def train(fold, seed):
    U.verify()
    d = OUT/fold/f'seed{seed}'; d.mkdir(parents=True, exist_ok=True)
    if (d/'training_complete.json').exists(): return
    td = U.Dataset('loso', fold, 'train', seed, 'pseudo'); vd = U.Dataset('loso', fold, 'val', seed, 'pseudo')
    vgt = U.gt_targets({r['sample_id'] for r in vd.rows})  # validation GT for selection only
    U.seed_all(seed); model = Decoder(); initial = U.state_hash(model); model = model.cuda()
    config = dict(setting='loso', supervision='pseudo', fold=fold, seed=seed, protocol_sha256=digest(U.OUT/'protocol.json'),
                  source_sha256=digest(__file__), initial_state_sha256=initial,
                  selection='best_loss.pt=min val pseudo loss; best_3d.pt=min val 3D cm; stop when both patience10 exhausted')
    if (d/'config.json').exists(): assert json.loads((d/'config.json').read_text()) == config
    else: atomic(d/'config.json', config)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    hist = []; first = 1; bl = b3 = math.inf; badl = bad3 = 0; elapsed = 0.
    if (d/'last.pt').exists():
        ck = torch.load(d/'last.pt', map_location='cpu', weights_only=False); assert ck['config'] == config
        model.load_state_dict(ck['state_dict']); opt.load_state_dict(ck['optimizer'])
        hist = ck['history']; first = ck['epoch']+1; bl, b3, badl, bad3 = ck['bl'], ck['b3'], ck['badl'], ck['bad3']
        elapsed = hist[-1]['seconds']
        torch.set_rng_state(ck['cpu_rng']); torch.cuda.set_rng_state_all(ck['cuda_rng'])
        np.random.set_state(ck['numpy_rng']); random.setstate(ck['python_rng']); del ck
    else:
        with prohibit_gaze_GT(): v, _ = U.epoch(model, vd, np.arange(len(vd.rows)), 'pseudo')
        v3, n3 = val_3d(model, vd, vgt); atomic(d/'initial_validation.json', dict(v, distance_3d_cm=v3, n3d=n3))
    started = time.time()
    for e in range(first, 101):
        if badl >= 10 and bad3 >= 10: break
        td.epoch = e; td.jitter = True
        order = np.random.default_rng(seed+e).permutation(len(td.rows))
        t = time.perf_counter()
        with prohibit_gaze_GT():
            tr, _ = U.epoch(model, td, order, 'pseudo', opt)
            v, _ = U.epoch(model, vd, np.arange(len(vd.rows)), 'pseudo')
        v3, n3 = val_3d(model, vd, vgt); v['distance_3d_cm'] = v3; v['n3d'] = n3
        il = v['loss'] < bl; i3 = v3 < b3
        bl = min(bl, v['loss']); b3 = min(b3, v3); badl = 0 if il else badl+1; bad3 = 0 if i3 else bad3+1
        rec = dict(epoch=e, train=tr, val=v, improved_loss=il, improved_3d=i3, patience_loss=badl, patience_3d=bad3,
                   epoch_seconds=time.perf_counter()-t, seconds=elapsed+time.time()-started,
                   order_sha256=hashlib.sha256(order.tobytes()).hexdigest())
        hist.append(rec)
        ck = dict(config=config, epoch=e, state_dict=model.state_dict(), validation=v)
        if il: U.save(d/'best_loss.pt', ck)
        if i3: U.save(d/'best_3d.pt', ck)
        U.save(d/'last.pt', dict(ck, optimizer=opt.state_dict(), history=hist, bl=bl, b3=b3, badl=badl, bad3=bad3,
               cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all(), numpy_rng=np.random.get_state(), python_rng=random.getstate()))
        atomic(d/'history.json', hist)
        print('DUAL_EPOCH', fold, seed, e, json.dumps(dict(loss=v['loss'], val3d=v3, pl=badl, p3=bad3)), flush=True)
    sel = {}
    for name, key in [('best_loss', lambda r: r['val']['loss']), ('best_3d', lambda r: r['val']['distance_3d_cm'])]:
        ck = torch.load(d/f'{name}.pt', map_location='cpu', weights_only=False)
        assert ck['epoch'] == min(hist, key=key)['epoch']
        sel[name] = dict(epoch=ck['epoch'], checkpoint_sha256=digest(d/f'{name}.pt'))
    atomic(d/'training_complete.json', dict(status='complete', epochs=len(hist), selected=sel,
           stop_reason='both_patience10' if (badl >= 10 and bad3 >= 10) else 'max100'))


def evaluate(fold, seed):
    d = OUT/fold/f'seed{seed}'; c = json.loads((d/'training_complete.json').read_text())
    gt = {r['sample_id']: r for r in map(json.loads, U.GT_PATH.read_text().splitlines())}
    from experiments.selfmvgte_reproduce_v1.metrics import evaluate as score
    test = U.Dataset('loso', fold, 'test', seed, 'pseudo', evaluation=True)
    for name in ['best_loss', 'best_3d']:
        out = d/f'evaluation_{name}.json'
        if out.exists(): continue
        assert c['selected'][name]['checkpoint_sha256'] == digest(d/f'{name}.pt')
        ck = torch.load(d/f'{name}.pt', map_location='cpu', weights_only=False)
        model = Decoder().cuda(); model.load_state_dict(ck['state_dict']); model.eval()
        _, pred = U.epoch(model, test, np.arange(len(test.rows)), 'pseudo', collect=True)
        r = score(test.rows, pred, gt); atomic(d/f'scored_{name}.json', r.pop('predictions'))
        r.update(fold=fold, seed=seed, checkpoint=f'{name}.pt', epoch=ck['epoch'], validation=ck['validation'],
                 checkpoint_sha256=c['selected'][name]['checkpoint_sha256'])
        atomic(out, r); print('DUAL_EVAL', fold, name, ck['epoch'], json.dumps(r['pooled']['distance_3d_cm']), flush=True)


def report(seed=42):
    K = U.KEYS; rows = []; agg = {'old_best_loss': [], 'best_loss': [], 'best_3d': []}
    for fold in SCENES:
        old = json.loads((LOSO_OLD/fold/f'seed{seed}'/'evaluation.json').read_text())
        new = {n: json.loads((OUT/fold/f'seed{seed}'/f'evaluation_{n}.json').read_text()) for n in ['best_loss', 'best_3d']}
        h = json.loads((OUT/fold/f'seed{seed}'/'history.json').read_text())
        agg['old_best_loss'].append(old['pooled']); agg['best_loss'].append(new['best_loss']['pooled']); agg['best_3d'].append(new['best_3d']['pooled'])
        rows.append((fold, old, new, len(h)))
    f = lambda v, n=2: f'{v:.{n}f}'
    L = ['', '## 4-fold pseudo-supervision, seed 42: best-loss vs best-val-3D (retrained 2026-10-26)', '',
         'Retrain under the unified protocol (src/experiments/unified_2x2/dual_select.py). Pseudo loss only for gradients; validation 3D (GT of the',
         'validation split only) computed each epoch for selection; both checkpoints saved in the same run; stop when both patience-10 counters exhausted.',
         'Same evaluator as above. Mean ± population std over the 4 folds.', '',
         '| Fold | Old best-loss ep | Old best-loss 3D | New best-loss ep | New best-loss 3D | Best-val-3D ep | Best-val-3D 3D | Val 3D at that ep | Epochs run |',
         '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for fold, old, new, n in rows:
        L.append(f"| {fold} | {old['epoch']} | {f(old['pooled']['distance_3d_cm'])} | {new['best_loss']['epoch']} | {f(new['best_loss']['pooled']['distance_3d_cm'])} | "
                 f"{new['best_3d']['epoch']} | {f(new['best_3d']['pooled']['distance_3d_cm'])} | {f(new['best_3d']['validation']['distance_3d_cm'])} | {n} |")
    L += ['', '| Selection | 3D cm | 2D (all views) | AP (all views) | Angle ° |', '|---|---:|---:|---:|---:|']
    for name, label in [('old_best_loss', 'Old best-loss (reused run)'), ('best_loss', 'New best-loss (retrain)'), ('best_3d', 'New best-val-3D (retrain)')]:
        a = agg[name]; m = lambda k, n=2: f"{np.mean([x[k] for x in a]):.{n}f} ± {np.std([x[k] for x in a]):.{n}f}"
        L.append(f"| {label} | {m('distance_3d_cm')} | {m('distance_2d', 4)} | {m('inout_ap', 4)} | {m('angular_error_degrees')} |")
    with (U.OUT/'RESULTS.md').open('a') as fh: fh.write('\n'.join(L)+'\n')
    atomic(OUT/'summary_seed42.json', {k: [dict(fold=fold, **{kk: x[kk] for kk in K}) for fold, x in zip(SCENES, v)] for k, v in agg.items()})
    print('\n'.join(L), flush=True)


if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('stage', choices=['task', 'report'])
    a.add_argument('--fold', choices=SCENES); a.add_argument('--seed', type=int, default=42, choices=[42])
    args = a.parse_args(); torch.set_num_threads(2)
    if args.stage == 'report': report(args.seed)
    else:
        d = OUT/args.fold/f'seed{args.seed}'; d.mkdir(parents=True, exist_ok=True)
        with (d/'task.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB); train(args.fold, args.seed); evaluate(args.fold, args.seed)
