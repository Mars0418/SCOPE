"""S-series: what do the image (semantic) features contribute in A3?

Variants (all = A3: A1 direction + surface-near sampling; four folds; paired with A3 of the same seed):
  A3_noSem      semantic features zeroed in training and test (geometry only); A0 seed init (same as A3)
  A3_dino448ar  DINOv2 ViT-L/14, aspect-preserving 448x336 (32x24 tokens)  -- encoder-comparison baseline
  A3_dino896    DINOv2 ViT-L/14, aspect-preserving 896x672 (64x48 tokens)
  A3_siglip2    SigLIP2-so400m/16 vision tower, 512x384 (32x24 tokens, 1152-d)
  A3_clip       CLIP ViT-L/14-336 vision tower, 448x336 (32x24 tokens)
  A3_heat       A3 + Gaze-LLE head-conditioned heatmap per view sampled at candidate projections
                (2 zero-initialised extra point-head inputs: mean and max over head-visible views)
S1 (diagnostic, no training): A3 checkpoints with semantic zeroed / replaced by another random test sample of the
same scene at test time.
GT 2D/inout train (as A3); 3D/eye GT only in evaluation.
"""
import argparse, json, time, zlib
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from torch import nn
from . import direction_swap_experiment as ds
from . import direction_swap_4fold as f4
from . import a3_surface_experiment as a3
from .training import read_jsonl, atomic_json, file_hash, seed_everything, run_epoch, model_arguments
from .model import RayMarchingDecoder, camera_project, sample_maps
from .evaluation import metrics_for

ROOT = ds.ROOT
OUT = ROOT / 'outputs/semantic_study_v1'
FEAT = ROOT / 'outputs/encoder_features_v1'
FOLDS = f4.FOLDS
VARIANTS = {'A3_noSem': dict(sem='zero', dim=1024), 'A3_dino448ar': dict(sem='dino448ar', dim=1024),
            'A3_dino896': dict(sem='dino896', dim=1024), 'A3_siglip2': dict(sem='siglip2', dim=1152),
            'A3_clip': dict(sem='clip', dim=1024), 'A3_heat': dict(sem='v2', dim=1024, heat=True)}


@lru_cache(maxsize=48)
def store(kind, sid):
    with np.load(FEAT / kind / (sid.replace('/', '__') + '.npz')) as a:
        return {k: a[k].copy() for k in a.files}


class Dataset(a3.Dataset):
    def __init__(self, rows, labels=None, seed=42, spec=None, s1=None):
        super().__init__(rows, 'lookat_psi', labels, seed); self.spec = spec or dict(sem='v2'); self.s1 = s1

    def batch(self, indices, device):
        tensors, gt, ids = super().batch(indices, device)  # A3 inputs with the cached v2 DINO maps
        sem = self.spec['sem']
        if sem == 'zero':
            tensors['semantic'] = torch.zeros(len(ids), 6, self.spec['dim'], 1, 1, device=device)
        elif sem != 'v2':
            tensors['semantic'] = torch.from_numpy(np.stack([store(sem, s)['semantic'] for s in ids])).to(device)
        if self.spec.get('heat'):
            h = [store('heat', s) for s in ids]
            tensors['heatmap'] = torch.from_numpy(np.stack([x['heatmap'] for x in h]).astype(np.float32)).to(device)
            tensors['head'] = torch.from_numpy(np.stack([x['head'] for x in h])).to(device)
        if self.s1 == 'sem_zero':
            tensors['semantic'] = torch.zeros_like(tensors['semantic'])
        elif self.s1 == 'sem_swap':  # another random test sample of the same scene, fixed rng per sample id
            swapped = []
            for s in ids:
                pool = [r['sample_id'] for r in self.rows if r['scene'] == s.split('/')[0] and r['sample_id'] != s]
                other = pool[np.random.default_rng(zlib.crc32(s.encode())).integers(len(pool))]
                swapped.append(ds.semantic(next(r for r in self.rows if r['sample_id'] == other)['feature_cache_path']))
            tensors['semantic'] = torch.from_numpy(np.stack(swapped)).to(device)
        return tensors, gt, ids


class HeatDecoder(RayMarchingDecoder):
    """A3 decoder + [mean, max] of the per-view Gaze-LLE heatmap at candidate projections (head-visible views)."""
    def __init__(self, **kw):
        super().__init__(**kw); first = self.point_head[0]
        self.point_head[0] = nn.Conv1d(first.in_channels + 2, first.out_channels, 1)

    @classmethod
    def from_base(cls, state, args):
        m = cls(**args); s = dict(state); w = s['point_head.0.weight']
        s['point_head.0.weight'] = torch.cat([w, torch.zeros(w.shape[0], 2, 1, dtype=w.dtype)], 1); m.load_state_dict(s); return m


def build_model(spec, seed):
    ip = f4.init_path(seed); init = torch.load(ip, map_location='cpu', weights_only=True); args = dict(init['model_arguments'])
    if spec['dim'] != args['semantic_dim']:
        seed_everything(seed); args['semantic_dim'] = spec['dim']; model = RayMarchingDecoder(**args); src = f'fresh init seed {seed} (dim {spec["dim"]})'
    elif spec.get('heat'):
        model = HeatDecoder.from_base(init['state_dict'], args); src = f'A0 init seed {seed} + zero heat columns'
    else:
        model = RayMarchingDecoder(**args); model.load_state_dict(init['state_dict']); src = f'A0 init seed {seed}'
    return model, args, src


class HeatRunner(nn.Module):
    """Computes heat features from the same uv the decoder uses (camera_project of the queries)."""
    def __init__(self, model):
        super().__init__(); self.model = model

    def forward(self, cache):
        uv, _, _ = camera_project(cache['query_xyz_m'].float(), cache['K'], cache['RT'], cache['image_hw'])
        uv = torch.nan_to_num(uv, nan=-10., posinf=10., neginf=-10.)
        valid = cache['head'][:, :, None].float()
        h = sample_maps(cache['heatmap'][:, :, None], uv).squeeze(-1) * valid
        feat = torch.stack([h.sum(1) / valid.sum(1).clamp_min(1), h.amax(1)], 1)
        inner = self.model.point_head[0]
        def hook(module, inp):
            return (torch.cat([inp[0], feat], 1),)
        handle = inner.register_forward_pre_hook(hook)
        try:
            return RayMarchingDecoder.forward(self.model, cache)
        finally:
            handle.remove()


def wrap(model, spec):
    return HeatRunner(model) if spec.get('heat') else model


def run_dir(fold, variant, seed):
    return OUT / fold / f'seed{seed}' / variant


def train(fold, variant, seed=42):
    spec = VARIANTS[variant]; d = run_dir(fold, variant, seed); d.mkdir(parents=True, exist_ok=True)
    if (d / 'run.json').exists() and json.loads((d / 'run.json').read_text())['status'] == 'complete': return
    cfg = ds.configuration(fold); rows = ds.rows_for(fold); labels = ds.train_labels()
    model, args, src = build_model(spec, seed); seed_everything(seed); model = model.cuda(); runner = wrap(model, spec)
    training = [r for r in rows if r['split'] == 'train']; validation = [r for r in rows if r['split'] == 'val']
    td, vd = Dataset(training, labels, seed, spec), Dataset(validation, labels, seed, spec)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['optimizer']['learning_rate'])
    start = time.time(); best = float('inf'); bad = 0; history = []; first = 1
    if (d / 'last.pt').exists():
        c = torch.load(d / 'last.pt', map_location='cpu', weights_only=False)
        model.load_state_dict(c['state_dict']); optimizer.load_state_dict(c['optimizer']); best, bad, history, first = c['best'], c['bad'], c['history'], c['epoch'] + 1
    for epoch in range(first, cfg['optimizer']['epochs'] + 1):
        order = np.random.default_rng(seed + epoch).permutation(len(training)); td.set_epoch(epoch, True); vd.set_epoch(0, False)
        tr = run_epoch(runner, td, order, 'cuda', cfg, optimizer)
        with torch.no_grad(): va = run_epoch(runner, vd, np.arange(len(validation)), 'cuda', cfg)
        history.append(dict(epoch=epoch, train=tr, val=va, seconds=time.time() - start)); print(json.dumps(history[-1]), flush=True)
        info = dict(state_dict=model.state_dict(), model_arguments=args, variant=variant, fold=fold, seed=seed, epoch=epoch, val_loss=va['loss'], init=src,
                    manifest_sha256=file_hash(ds.fold_dir(fold) / 'manifest.jsonl'))
        if va['loss'] < best:
            best, bad = va['loss'], 0; torch.save(info, d / 'best.pt.tmp'); (d / 'best.pt.tmp').replace(d / 'best.pt')
        else:
            bad += 1
        torch.save(dict(info, optimizer=optimizer.state_dict(), best=best, bad=bad, history=history), d / 'last.pt.tmp'); (d / 'last.pt.tmp').replace(d / 'last.pt')
        atomic_json(d / 'history.json', history)
        atomic_json(d / 'run.json', dict(status='training', fold=fold, seed=seed, variant=variant, epoch=epoch, best_validation_loss=best, init=src, seconds=time.time() - start))
        if bad >= cfg['optimizer']['patience']: break
    r = json.loads((d / 'run.json').read_text()); r['status'] = 'complete'; atomic_json(d / 'run.json', r)


def predict(model, dset, rows):
    gt2 = {r['sample_id']: r for r in read_jsonl(ds.V2 / 'labels2d.jsonl')}; gt3 = {r['sample_id']: r for r in read_jsonl(ds.V2 / 'evaluation_only.jsonl')}
    preds = []
    with torch.no_grad():
        for off in range(0, len(rows), 8):
            idx = list(range(off, min(off + 8, len(rows)))); inp, _, _ = dset.batch(idx, 'cuda'); res = model(inp)
            for b, j in enumerate(idx):
                r = rows[j]; sid = r['sample_id']; lab = gt3.get(sid, {})
                target, eye = ds.valid_point(lab.get('target_3d', {})), ds.valid_point(lab.get('eye_3d', {}))
                xyz = res['gaze_xyz_m'][b].cpu().numpy(); uv = res['reprojected_uv'][b].cpu().numpy(); prob = res['inout_probability'][b].cpu().numpy()
                views = []
                for i, v in enumerate(r['views']):
                    l = gt2[sid]; ok = bool(l['location_valid'][i])
                    views.append(dict(distance_2d=float(np.linalg.norm(uv[i] - np.asarray(l['uv'][i]))) if ok else None, inout_valid=bool(l['inout_valid'][i]),
                                      inout_gt=l['inout'][i], inout_probability=float(prob[i]), head_visible=v['head_bbox_xyxy'] is not None))
                preds.append(dict(sample_id=sid, gaze_xyz=xyz.tolist(), distance_3d=None if target is None else float(np.linalg.norm(xyz - target)),
                                  angle_degrees=None if (target is None or eye is None) else ds.angle_deg(xyz - eye, target - eye),
                                  radial_error=None if (target is None or eye is None) else float(np.linalg.norm(xyz - eye) - np.linalg.norm(target - eye)), views=views))
    return preds


def evaluate(fold, variant, seed=42):
    spec = VARIANTS[variant]; out = OUT / fold / f'seed{seed}' / 'evaluation'; out.mkdir(parents=True, exist_ok=True); seed_everything(42)
    rows = [r for r in ds.rows_for(fold) if r['split'] == 'test']
    c = torch.load(run_dir(fold, variant, seed) / 'best.pt', map_location='cpu', weights_only=True)
    model, _, _ = build_model(spec, seed); model.load_state_dict(c['state_dict']); model = model.cuda().eval()
    preds = predict(wrap(model, spec), Dataset(rows, None, seed, spec), rows)
    (out / f'predictions_{variant}.jsonl').write_text(''.join(json.dumps(x) + '\n' for x in preds))
    ref = {x['sample_id']: x for x in read_jsonl(a3.OUT / fold / f'seed{seed}' / 'evaluation' / 'predictions_A3_surface.jsonl')}
    atomic_json(out / f'metrics_{variant}.json', dict(fold=fold, seed=seed, variant=variant, metrics=metrics_for(preds, 'raw_calibration_unit'),
        A3_same_seed=metrics_for([ref[x['sample_id']] for x in preds], 'raw_calibration_unit'),
        paired_3d_vs_A3=ds.paired([ref[x['sample_id']] for x in preds], preds, 'distance_3d'), epoch=c['epoch'], init=c['init'], units_verified=False))
    print('EVAL', fold, variant, seed, flush=True)


def s1(fold, seed):
    """Test-time ablation of a trained A3 model (no retraining)."""
    out = OUT / 'S1'; out.mkdir(parents=True, exist_ok=True); seed_everything(42)
    rows = [r for r in ds.rows_for(fold) if r['split'] == 'test']
    c = torch.load(a3.run_dir(fold, seed) / 'best.pt', map_location='cpu', weights_only=True)
    model = RayMarchingDecoder(**c['model_arguments']); model.load_state_dict(c['state_dict']); model = model.cuda().eval(); res = {}
    for mode in [None, 'sem_zero', 'sem_swap']:
        preds = predict(model, Dataset(rows, None, seed, dict(sem='v2'), s1=mode), rows)
        res[mode or 'none'] = metrics_for(preds, 'raw_calibration_unit')
    atomic_json(out / f'{fold}_seed{seed}.json', dict(fold=fold, seed=seed, metrics=res, note='none must reproduce A3 evaluation'))
    print('S1', fold, seed, {k: round(v['distance_3d']['mean'], 2) for k, v in res.items()}, flush=True)


def main():
    p = argparse.ArgumentParser(); p.add_argument('stage', choices=['task']); p.add_argument('--tasks'); p.add_argument('--index', type=int); a = p.parse_args()
    parts = Path(a.tasks).read_text().splitlines()[a.index].split()
    if parts[0] == 's1': s1(parts[1], int(parts[2]))
    elif parts[0] == 'train': train(parts[1], parts[2], int(parts[3]))
    elif parts[0] == 'evaluate': evaluate(parts[1], parts[2], int(parts[3]))
    else: raise ValueError(parts)


if __name__ == '__main__':
    main()
