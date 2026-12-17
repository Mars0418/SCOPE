"""Self-MVGTE "clean GT" variant on MVGT 4-fold leave-one-scene (user-approved 2026-11-05).
Starts from unified_2x2 loso_gt3d (= UNI22 GT3D cell); old code imported read-only, never modified.
REMOVED / CHANGED (everything that only exists for the Gaze-LLE teacher's noisy pseudo labels):
  1. Gaze-LLE teacher removed entirely: no teacher heatmaps, no Eq.14-17 teacher ROI/surface target, no teacher
     in/out soft labels; the angular/visibility filtering used to build pseudo labels is therefore gone too.
  2. In/out BCE: teacher soft labels on head-visible views  ->  GT per-view in-frame label from the released MVGT
     annotation (visibility true/occlusion = 1, false = 0), on ALL six views (no head-visibility mask).
  3. Spatial term: GT 3D KL, target = normalised exp(-|q-T|^2 / (2 (0.05 S)^2)) over supported candidates
     (same sigma as the GT3D cell), T = released triangulated target (train/val only).
KEPT unchanged: frozen DINOv2 ViT-L 448 features, DA3 depth (head-box median scale), fixed official GaT direction
(equal world mean), 5x5x48 = 1200 ray candidates with train-time distance jitter, paper-v2 CNN scorer + soft
occlusion, estimated eye, loss = 10*KL + BCE, Adam 1e-4, batch 8, max 100 epochs, validation once per epoch,
checkpoint = minimum validation loss, patience 10. Test GT only read by the evaluator."""
import argparse, fcntl, hashlib, json, math, random, time
from pathlib import Path
import numpy as np, torch
from torch.nn import functional as F
from experiments.selfmvgte_paper_v2.model import Decoder, targets
from experiments.selfmvgte_paper_v2.common import ROOT, atomic, digest
from experiments.selfmvgte_reproduce_v1.loso_protocol import prohibit_gaze_GT
from experiments.selfmvgte_reproduce_v1.splits import SCENES
from experiments.unified_2x2 import run as uni

OUT = ROOT/'outputs/selfmvgte_cleangt_v1'
GT_PATH = uni.GT_PATH

def gt_inout(ids):
    out = {}
    for line in GT_PATH.read_text().splitlines():
        r = json.loads(line)
        if r['sample_id'] in ids: out[r['sample_id']] = {v['camera']: float(bool(v['in_frame_label'])) for v in r['views']}
    assert set(out) == set(ids); return out

class Dataset(uni.Dataset):
    def __init__(self, fold, split, seed, evaluation=False):
        super().__init__('loso', fold, split, seed, 'gt3d', evaluation)
        self.inout = gt_inout({r['sample_id'] for r in self.rows}) if split != 'test' else None
    def batch(self, indices, device='cuda'):
        x, y, ids = super().batch(indices, device)
        for k in ['pseudo_uv', 'pseudo_location_valid', 'pseudo_inout', 'pseudo_inout_valid']: y.pop(k)   # teacher removed
        if self.inout is not None:
            cams = [[v['camera'] for v in self.rows[int(i)]['views']] for i in indices]
            y['gt_inout'] = torch.tensor([[self.inout[s][c] for c in cs] for s, cs in zip(ids, cams)], device=device)
        return x, y, ids

def loss(p, x, y):
    q, good = targets(p, x, y, 'gt3d')
    each = (q*(q.clamp_min(1e-12).log()-p['log_probabilities'])).sum(-1)
    kl = each[good].mean() if good.any() else p['log_probabilities'].sum()*0
    bce = F.binary_cross_entropy(p['inout_probability'].clamp(1e-6, 1-1e-6), y['gt_inout'])
    return 10*kl+bce, dict(kl=float(kl.detach()), inout_bce=float(bce.detach()), spatial_samples=int(good.sum()),
                           inout_views=int(y['gt_inout'].numel()), supervised_samples=len(y['gt_inout']))

def epoch(model, data, order, optimizer=None, collect=False):
    model.train(optimizer is not None)
    s = dict(kl=0., bce=0., spatial=0, views=0, samples=0); pred = {}
    for st in range(0, len(order), 8):
        x, y, ids = data.batch(order[st:st+8])
        with torch.set_grad_enabled(optimizer is not None):
            p = model(x)
            if not collect:
                v, d = loss(p, x, y); assert torch.isfinite(v), ('nonfinite_loss', ids)
                if optimizer is not None:
                    optimizer.zero_grad(set_to_none=True); v.backward()
                    assert all(a.grad is None or torch.isfinite(a.grad).all() for a in model.parameters()); optimizer.step()
                s['kl'] += d['kl']*d['spatial_samples']; s['bce'] += d['inout_bce']*d['inout_views']
                s['spatial'] += d['spatial_samples']; s['views'] += d['inout_views']
        s['samples'] += len(ids)
        if collect:
            for i, sid in enumerate(ids):
                pred[sid] = dict(gaze_xyz_m=p['gaze_xyz_m'][i].cpu().tolist(), estimated_eye_xyz_m=uni.inputs.geometry(sid)['eye_xyz_m'].tolist(),
                                 reprojected_uv_undistorted=p['reprojected_uv'][i].cpu().tolist(), inout_probability=p['inout_probability'][i].cpu().tolist())
    kl = s['kl']/max(1, s['spatial']); bce = s['bce']/max(1, s['views'])
    return dict(loss=10*kl+bce, kl=kl, inout_bce=bce, samples=s['samples'], spatial_samples=s['spatial'], inout_views=s['views']), pred

def run_dir(fold, seed): return OUT/'runs'/fold/f'seed{seed}'

def smoke():
    uni.verify(); uni.seed_all(17); rec = []
    for fold in SCENES:
        ids = {s: {r['sample_id'] for r in uni.rows_for('loso', fold, s)} for s in ['train', 'val', 'test']}
        assert not ids['train'] & ids['test'] and not ids['val'] & ids['test']
        d = Dataset(fold, 'train', 42); m = Decoder().cuda(); x, y, _ = d.batch(np.arange(8))
        assert not any(k.startswith('pseudo') for k in y) and 'gt_inout' in y and y['gt_inout'].shape == (8, 6)
        with torch.no_grad(): v0, det = loss(m(x), x, y)
        o = torch.optim.Adam(m.parameters(), lr=1e-4)
        for _ in range(8): o.zero_grad(); v, _ = loss(m(x), x, y); v.backward(); o.step()
        with torch.no_grad(): v1, _ = loss(m(x), x, y)
        assert float(v1) < float(v0); rec.append(dict(fold=fold, loss_before=float(v0), loss_after=float(v1), **det))
        t = Dataset(fold, 'test', 42, evaluation=True); assert t.inout is None and t.gt is None
        del m, o; torch.cuda.empty_cache()
    OUT.mkdir(parents=True, exist_ok=True)
    atomic(OUT/'smoke.json', dict(status='passed', tests=rec, unified_protocol_sha256=digest(uni.OUT/'protocol.json'), source_sha256=digest(Path(__file__))))
    print('CLEANGT_SMOKE_PASSED', json.dumps(rec), flush=True)

def train(fold, seed):
    sm = json.loads((OUT/'smoke.json').read_text()); assert sm['status'] == 'passed' and sm['source_sha256'] == digest(Path(__file__))
    d = run_dir(fold, seed); d.mkdir(parents=True, exist_ok=True)
    if (d/'training_complete.json').exists(): return
    uni.seed_all(seed); model = Decoder(); init = uni.state_hash(model); model = model.cuda()
    config = dict(variant='selfmvgte_cleangt_v1', fold=fold, seed=seed, source_sha256=digest(Path(__file__)), initial_state_sha256=init,
                  selection='minimum validation loss (10KL+BCE, GT in/out), validated once per epoch, earliest tie')
    if (d/'config.json').exists(): assert json.loads((d/'config.json').read_text()) == config
    else: atomic(d/'config.json', config)
    td, vd = Dataset(fold, 'train', seed), Dataset(fold, 'val', seed)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4); hist = []; first = 1; best = math.inf; bad = 0; el = 0.
    if (d/'last.pt').exists():
        ck = torch.load(d/'last.pt', map_location='cpu', weights_only=False); assert ck['config'] == config
        model.load_state_dict(ck['state_dict']); opt.load_state_dict(ck['optimizer']); hist = ck['history']; first = ck['epoch']+1
        best = ck['best']; bad = ck['bad']; el = hist[-1]['seconds']
        torch.set_rng_state(ck['cpu_rng']); torch.cuda.set_rng_state_all(ck['cuda_rng']); np.random.set_state(ck['numpy_rng']); random.setstate(ck['python_rng'])
    else:
        v, _ = epoch(model, vd, np.arange(len(vd.rows))); atomic(d/'initial_validation.json', v)
    st = time.time()
    for e in range(first, 101):
        if bad >= 10: break
        td.epoch = e; td.jitter = True; order = np.random.default_rng(seed+e).permutation(len(td.rows))
        tr, _ = epoch(model, td, order, opt); va, _ = epoch(model, vd, np.arange(len(vd.rows)))
        imp = va['loss'] < best; best = min(best, va['loss']); bad = 0 if imp else bad+1
        r = dict(epoch=e, train=tr, val=va, improved=imp, patience_used=bad, seconds=el+time.time()-st); hist.append(r)
        ck = dict(config=config, epoch=e, state_dict=model.state_dict(), validation=va)
        if imp: uni.save(d/'best_loss.pt', ck)
        uni.save(d/'last.pt', dict(ck, optimizer=opt.state_dict(), history=hist, best=best, bad=bad, cpu_rng=torch.get_rng_state(),
                 cuda_rng=torch.cuda.get_rng_state_all(), numpy_rng=np.random.get_state(), python_rng=random.getstate()))
        atomic(d/'history.json', hist); atomic(d/'progress.json', r); print('CLEANGT_EPOCH', fold, seed, json.dumps(r), flush=True)
    sel = min(hist, key=lambda r: r['val']['loss']); ck = torch.load(d/'best_loss.pt', map_location='cpu', weights_only=False)
    assert ck['epoch'] == sel['epoch']
    atomic(d/'training_complete.json', dict(status='complete', epochs=len(hist), selected_epoch=ck['epoch'], checkpoint_sha256=digest(d/'best_loss.pt'),
           stop_reason='validation_loss_patience10' if bad >= 10 else 'max100'))

def evaluate(fold, seed):
    d = run_dir(fold, seed); c = json.loads((d/'training_complete.json').read_text())
    if (d/'evaluation.json').exists(): return
    ck = torch.load(d/'best_loss.pt', map_location='cpu', weights_only=False)
    model = Decoder().cuda(); model.load_state_dict(ck['state_dict']); model.eval()
    test = Dataset(fold, 'test', seed, evaluation=True)
    with prohibit_gaze_GT(), torch.no_grad(): _, pred = epoch(model, test, np.arange(len(test.rows)), collect=True)
    gt = {r['sample_id']: r for r in map(json.loads, GT_PATH.read_text().splitlines())}
    from experiments.selfmvgte_reproduce_v1.metrics import evaluate as score
    res = score(test.rows, pred, gt)
    atomic(d/'predictions.json', pred); atomic(d/'scored_predictions.json', res.pop('predictions'))
    res.update(status='complete', fold=fold, seed=seed, checkpoint='best_loss.pt', epoch=ck['epoch'], checkpoint_sha256=c['checkpoint_sha256'], validation=ck['validation'])
    atomic(d/'evaluation.json', res); print('CLEANGT_EVAL', fold, seed, json.dumps(res['pooled']), flush=True)

if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('stage', choices=['smoke', 'task']); a.add_argument('--fold', choices=SCENES); a.add_argument('--seed', type=int, default=42)
    args = a.parse_args(); torch.set_num_threads(2)
    if args.stage == 'smoke': smoke()
    else:
        d = run_dir(args.fold, args.seed); d.mkdir(parents=True, exist_ok=True)
        with (d/'task.lock').open('a') as lk:
            fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB); uni.verify(); train(args.fold, args.seed); evaluate(args.fold, args.seed)
