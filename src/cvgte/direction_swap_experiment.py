"""Direction-only swap under the A0 (Pi3X uniform, GT2D ROI+surface KL10+BCE) protocol.

Variants: baseline (cached original GaT equal-mean direction) vs lookat_psi (look-at corrected,
psi-weighted). Everything else - Pi3X depth, DINO maps, eye, P95 interval, 5x5x48 uniform queries,
init, seed, optimizer, loss - is read from the A0 run unchanged. Folds: Kitchen (A0 split) and Shop.
GT 2D/inout supervise training; 3D/eye GT only in evaluate. Old code/results are never modified.
"""
import argparse, hashlib, json, math, time
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from .training import read_jsonl, atomic_json, file_hash, seed_everything, loss_parameters, run_epoch, label_arrays
from .model import RayMarchingDecoder, self_supervised_loss, camera_project, sample_maps
from .evaluation import valid_point, metrics_for
from .surface_sampling import queries
from .geometry import cone_rays
from .direction_lookat import fuse, angle_deg, PSI_FLOOR

ROOT = Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project')
A0 = ROOT / 'outputs/surface_sampling_gt_pi3x/full'
V2 = ROOT / 'outputs/mvgt_preprocessed_full_v2'
OUT = ROOT / 'outputs/direction_swap_v1'
SCENES = ['Commons', 'Kitchen', 'Lab', 'Shop']  # A0 shard concatenation order
VARIANTS = ['baseline', 'lookat_psi']
FOLDS = ['Kitchen', 'Shop']


def configuration(fold):
    c = json.loads((A0 / 'config.json').read_text())
    c.update(experiment='direction_swap_v1', test_scene=fold, train_scenes=[s for s in SCENES if s != fold],
             direction_variants={'baseline': 'cached GaT equal mean, no perspective correction (A0)',
                                 'lookat_psi': f'look-at corrected per view, weight=max(cos psi,0)+{PSI_FLOOR}'},
             only_change='direction_world and the 5x5 +/-12deg rays derived from it')
    return c


def shard_rows():
    rows = []
    for s in SCENES:
        rows += read_jsonl(A0 / 'shards' / s / 'manifest.jsonl')
    return rows


@lru_cache(maxsize=64)
def arrays(p):
    with np.load(p) as a:
        return {k: a[k] for k in a.files if k not in ('proposal_cloud', 'surface_centers', 'surface_widths', 'surface_counts')}


@lru_cache(maxsize=64)
def semantic(p):
    with np.load(p) as a:
        return a['semantic'].copy()


def build_directions():
    """CPU stage: input-only direction table for every shard row (all scenes)."""
    OUT.mkdir(parents=True, exist_ok=True)
    out, worst = [], 0.
    for r in shard_rows():
        with np.load(r['feature_cache_path']) as f:
            gat, head, eye, RT = f['camera_directions_gat'], f['head_available'], f['eye_xyz_m'], f['RT']
        a = arrays(r['cache_path'])
        res = fuse(r['views'], gat, head, RT, eye)
        recomputed = angle_deg(res['original'], a['direction_world'])
        worst = max(worst, recomputed)
        rays_ok = float(np.abs(cone_rays(a['direction_world'], 5, 12) - a['rays_world']).max())
        out.append(dict(sample_id=r['sample_id'], scene=r['scene'], original=a['direction_world'].tolist(),
                        lookat_equal=res['lookat_equal'].tolist(), lookat_psi=res['lookat_psi'].tolist(),
                        original_recompute_error_deg=recomputed, cached_rays_max_abs_error=rays_ok,
                        change_deg=angle_deg(res['lookat_psi'], a['direction_world']), views=res['views']))
    (OUT / 'directions.jsonl').write_text(''.join(json.dumps(x) + '\n' for x in out))
    summary = dict(rows=len(out), max_original_recompute_error_deg=worst,
                   max_cached_rays_error=max(x['cached_rays_max_abs_error'] for x in out),
                   median_change_deg=float(np.median([x['change_deg'] for x in out])),
                   GT_input=False, psi_floor=PSI_FLOOR, source_sha256=file_hash(Path(__file__).with_name('direction_lookat.py')))
    atomic_json(OUT / 'directions_summary.json', summary)
    print(json.dumps(summary), flush=True)
    if worst > .05:
        raise RuntimeError('Recomputed original direction does not match cache; basis/order mismatch')


@lru_cache(maxsize=1)
def direction_table():
    return {x['sample_id']: np.asarray(x['lookat_psi'], np.float32) for x in read_jsonl(OUT / 'directions.jsonl')}


def scene_input(r, variant):
    a = dict(arrays(r['cache_path']))
    if variant == 'lookat_psi':
        d = direction_table()[r['sample_id']]
        a['direction_world'] = d
        a['rays_world'] = cone_rays(d, 5, 12).astype(np.float32)
    elif variant != 'baseline':
        raise ValueError(variant)
    return a


def build_input(r, variant, epoch=0, jitter=False):
    a = scene_input(r, variant)
    result = {k: a[k].copy() for k in ['depth_m', 'depth_valid', 'K', 'RT', 'image_hw', 'scene_scale_m']}
    result['semantic'] = semantic(r['feature_cache_path'])
    result['query_xyz_m'] = queries(a, r['sample_id'], 'uniform', epoch, 42, jitter)[0]
    return result


class Dataset:
    def __init__(self, rows, variant, labels=None):
        self.rows, self.variant, self.labels, self.epoch, self.jitter = rows, variant, labels, 0, False

    def set_epoch(self, epoch, jitter=False):
        self.epoch, self.jitter = epoch, jitter

    def batch(self, indices, device):
        chosen = [self.rows[int(i)] for i in indices]
        inputs = [build_input(r, self.variant, self.epoch, self.jitter) for r in chosen]
        tensors = {k: torch.from_numpy(np.stack([x[k] for x in inputs])).to(device) for k in inputs[0]}
        gt = None
        if self.labels is not None:
            lab = [label_arrays(self.labels[r['sample_id']]) for r in chosen]
            gt = {k: torch.from_numpy(np.stack([x[k] for x in lab])).to(device) for k in lab[0]}
        return tensors, gt, [r['sample_id'] for r in chosen]


def validation_subjects(config, rows):
    chosen = set()
    for scene in config['train_scenes']:
        subjects = sorted({r['subject'] for r in rows if r['scene'] == scene})
        subjects.sort(key=lambda s: hashlib.sha256(f'{config["seed"]}:{scene}:{s}'.encode()).hexdigest())
        n = min(len(subjects) - 1, max(1, math.ceil(len(subjects) * config['validation_fraction']))) if len(subjects) > 1 else 0
        chosen |= {(scene, s) for s in subjects[:n]}
    return chosen


def fold_dir(fold):
    return OUT / fold


def setup(fold):
    cfg = configuration(fold)
    d = fold_dir(fold); d.mkdir(parents=True, exist_ok=True)
    labels = {r['sample_id']: r for r in read_jsonl(V2 / 'labels2d.jsonl')}
    rows = shard_rows()
    val = validation_subjects(cfg, rows)
    kept, excluded = [], []
    for r in rows:
        r = dict(r)
        r['split'] = 'test' if r['scene'] == fold else ('val' if (r['scene'], r['subject']) in val else 'train')
        if r['split'] != 'test' and not any(labels[r['sample_id']]['location_valid']):
            excluded.append(dict(sample_id=r['sample_id'], reason='no_GT2D_location')); continue
        ok = True
        with torch.no_grad():
            for v in VARIANTS:  # label-free paired input eligibility
                inp = build_input(r, v)
                uv, z, valid = camera_project(torch.from_numpy(inp['query_xyz_m'])[None], torch.from_numpy(inp['K'])[None],
                                              torch.from_numpy(inp['RT'])[None], torch.from_numpy(inp['image_hw'])[None])
                depth = sample_maps(torch.from_numpy(inp['depth_m'])[None, :, None], uv).squeeze(-1)
                ok &= bool((valid & (depth > 0)).any())
        if not ok:
            excluded.append(dict(sample_id=r['sample_id'], reason='no_input_projection_either_variant')); continue
        kept.append(r)
    (d / 'manifest.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in kept))
    (d / 'config.json').write_text(json.dumps(cfg, indent=2))
    a0_ids = None
    if fold == 'Kitchen':
        a0 = read_jsonl(A0 / 'manifest.jsonl')
        a0_ids = dict(identical_rows_and_splits=[(r['sample_id'], r['split']) for r in a0] == [(r['sample_id'], r['split']) for r in kept])
    atomic_json(d / 'protocol.json', dict(fold=fold, counts={s: sum(r['split'] == s for r in kept) for s in ['train', 'val', 'test']},
        validation_subjects=sorted(map(list, val)), excluded=excluded, manifest_sha256=file_hash(d / 'manifest.jsonl'),
        initial_state=str(A0 / 'initial_state.pt'), initial_sha256=file_hash(A0 / 'initial_state.pt'),
        directions_sha256=file_hash(OUT / 'directions.jsonl'), a0_reproduction_check=a0_ids,
        GT_policy='2D GT/inout train+val only; 3D/eye GT evaluation only; no GT-based filtering',
        primary_endpoint='test-scene 3D distance, paired lookat_psi minus baseline'))
    print('SETUP', fold, json.dumps(json.loads((d / 'protocol.json').read_text())['counts']), a0_ids, flush=True)


def rows_for(fold):
    return read_jsonl(fold_dir(fold) / 'manifest.jsonl')


def train_labels():
    return {r['sample_id']: r for r in read_jsonl(V2 / 'labels2d.jsonl')}


def smoke(fold):
    cfg = configuration(fold); seed_everything(42)
    rows = [r for r in rows_for(fold) if r['split'] == 'train'][:8]
    labels = train_labels(); init = torch.load(A0 / 'initial_state.pt', map_location='cpu', weights_only=True); report = {}
    for v in VARIANTS:
        ds = Dataset(rows, v, labels); model = RayMarchingDecoder(**init['model_arguments']).cuda(); model.load_state_dict(init['state_dict'])
        opt = torch.optim.Adam(model.parameters(), lr=cfg['optimizer']['learning_rate'])
        fixed, gt, ids = ds.batch(range(len(rows)), 'cuda')
        with torch.no_grad(): before = float(self_supervised_loss(model(fixed), gt, **loss_parameters(cfg))[0])
        for step in range(12):
            ds.set_epoch(step + 1, True); inp, lab, _ = ds.batch(range(len(rows)), 'cuda')
            opt.zero_grad(); loss, _ = self_supervised_loss(model(inp), lab, **loss_parameters(cfg)); loss.backward()
            if not torch.isfinite(loss): raise RuntimeError('nonfinite smoke')
            opt.step()
        with torch.no_grad(): after = float(self_supervised_loss(model(fixed), gt, **loss_parameters(cfg))[0])
        report[v] = dict(samples=ids, before=before, after=after)
    atomic_json(fold_dir(fold) / 'smoke.json', report); print(json.dumps(report), flush=True)
    if any(x['after'] >= x['before'] for x in report.values()): raise RuntimeError('smoke loss did not decrease')


def train(fold, variant):
    d = fold_dir(fold) / variant; d.mkdir(parents=True, exist_ok=True)
    if (d / 'run.json').exists() and json.loads((d / 'run.json').read_text())['status'] == 'complete': return
    cfg = configuration(fold); seed_everything(42); rows = rows_for(fold); labels = train_labels()
    training = [r for r in rows if r['split'] == 'train']; validation = [r for r in rows if r['split'] == 'val']
    td, vd = Dataset(training, variant, labels), Dataset(validation, variant, labels)
    init = torch.load(A0 / 'initial_state.pt', map_location='cpu', weights_only=True)
    model = RayMarchingDecoder(**init['model_arguments']).cuda(); model.load_state_dict(init['state_dict'])
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['optimizer']['learning_rate'])
    start = time.time(); best = float('inf'); bad = 0; history = []; first = 1
    if (d / 'last.pt').exists():
        c = torch.load(d / 'last.pt', map_location='cpu', weights_only=False)
        model.load_state_dict(c['state_dict']); optimizer.load_state_dict(c['optimizer'])
        best, bad, history, first = c['best'], c['bad'], c['history'], c['epoch'] + 1
    for epoch in range(first, cfg['optimizer']['epochs'] + 1):
        order = np.random.default_rng(42 + epoch).permutation(len(training)); td.set_epoch(epoch, True); vd.set_epoch(0, False)
        tr = run_epoch(model, td, order, 'cuda', cfg, optimizer)
        with torch.no_grad(): va = run_epoch(model, vd, np.arange(len(validation)), 'cuda', cfg)
        entry = dict(epoch=epoch, train=tr, val=va, seconds=time.time() - start,
                     order_sha256=hashlib.sha256('\n'.join(training[i]['sample_id'] for i in order).encode()).hexdigest())
        history.append(entry); print(json.dumps(entry), flush=True)
        info = dict(state_dict=model.state_dict(), model_arguments=init['model_arguments'], variant=variant, fold=fold, epoch=epoch,
                    val_loss=va['loss'], manifest_sha256=file_hash(fold_dir(fold) / 'manifest.jsonl'),
                    initial_sha256=file_hash(A0 / 'initial_state.pt'), directions_sha256=file_hash(OUT / 'directions.jsonl'))
        if va['loss'] < best:
            best, bad = va['loss'], 0; torch.save(info, d / 'best.pt.tmp'); (d / 'best.pt.tmp').replace(d / 'best.pt')
        else:
            bad += 1
        torch.save(dict(info, optimizer=optimizer.state_dict(), best=best, bad=bad, history=history), d / 'last.pt.tmp'); (d / 'last.pt.tmp').replace(d / 'last.pt')
        atomic_json(d / 'history.json', history)
        atomic_json(d / 'run.json', dict(status='training', fold=fold, variant=variant, epoch=epoch, best_validation_loss=best,
                                        train_samples=len(training), val_samples=len(validation), seconds=time.time() - start))
        if bad >= cfg['optimizer']['patience']: break
    r = json.loads((d / 'run.json').read_text()); r['status'] = 'complete'; atomic_json(d / 'run.json', r)


def predict(fold, variant, rows, gt2, gt3):
    c = torch.load(fold_dir(fold) / variant / 'best.pt', map_location='cpu', weights_only=True)
    model = RayMarchingDecoder(**c['model_arguments']).cuda(); model.load_state_dict(c['state_dict']); model.eval()
    ds = Dataset(rows, variant); out = []
    with torch.no_grad():
        for off in range(0, len(rows), 8):
            idx = list(range(off, min(off + 8, len(rows)))); inp, _, _ = ds.batch(idx, 'cuda'); res = model(inp)
            if not torch.isfinite(res['gaze_xyz_m']).all(): raise RuntimeError('nonfinite evaluation')
            for b, j in enumerate(idx):
                r = rows[j]; sid = r['sample_id']; lab = gt3.get(sid, {})
                target, eye = valid_point(lab.get('target_3d', {})), valid_point(lab.get('eye_3d', {}))
                xyz = res['gaze_xyz_m'][b].cpu().numpy(); uv = res['reprojected_uv'][b].cpu().numpy(); prob = res['inout_probability'][b].cpu().numpy()
                prior = scene_input(r, variant)['direction_world']; est_eye = arrays(r['cache_path'])['eye_xyz_m']
                angle = prior_angle = None
                if target is not None and eye is not None:
                    angle = angle_deg(xyz - eye, target - eye); prior_angle = angle_deg(prior, target - eye)
                views = []
                for i, v in enumerate(r['views']):
                    l = gt2[sid]; ok = bool(l['location_valid'][i])
                    views.append(dict(camera=v['camera'], predicted_uv=uv[i].tolist(), gt_uv=l['uv'][i] if ok else None,
                                      distance_2d=float(np.linalg.norm(uv[i] - np.asarray(l['uv'][i]))) if ok else None,
                                      inout_valid=bool(l['inout_valid'][i]), inout_gt=l['inout'][i], inout_probability=float(prob[i]),
                                      head_visible=v['head_bbox_xyxy'] is not None))
                out.append(dict(sample_id=sid, scene=r['scene'], variant=variant, gaze_xyz=xyz.tolist(), estimated_eye_xyz=est_eye.tolist(),
                                target_gt_xyz=None if target is None else target.tolist(),
                                distance_3d=None if target is None else float(np.linalg.norm(xyz - target)),
                                angle_degrees=angle, prior_direction_angle_degrees=prior_angle, views=views))
    del model; torch.cuda.empty_cache()
    return out, dict(epoch=c['epoch'], val_loss=c['val_loss'], manifest_sha256=c['manifest_sha256'], initial_sha256=c['initial_sha256'])


def paired(a, b, key):
    d = np.array([y[key] - x[key] for x, y in zip(a, b) if x[key] is not None and y[key] is not None])
    if not len(d): return None
    rng = np.random.default_rng(42); boots = [float(rng.choice(d, len(d)).mean()) for _ in range(2000)]
    return dict(n=int(len(d)), mean=float(d.mean()), median=float(np.median(d)), bootstrap95=np.percentile(boots, [2.5, 97.5]).tolist(),
                improved_fraction=float((d < 0).mean()), note='lookat_psi minus baseline; frame-level bootstrap, frames are correlated')


def evaluate(fold):
    d = fold_dir(fold) / 'evaluation'; d.mkdir(parents=True, exist_ok=True); seed_everything(42)
    rows = [r for r in rows_for(fold) if r['split'] == 'test']
    gt2 = {r['sample_id']: r for r in read_jsonl(V2 / 'labels2d.jsonl')}
    gt3 = {r['sample_id']: r for r in read_jsonl(V2 / 'evaluation_only.jsonl')}
    preds, ckpt = {}, {}
    for v in VARIANTS:
        preds[v], ckpt[v] = predict(fold, v, rows, gt2, gt3)
        (d / f'predictions_{v}.jsonl').write_text(''.join(json.dumps(x) + '\n' for x in preds[v]))
    for k in ['manifest_sha256', 'initial_sha256']:
        if ckpt['baseline'][k] != ckpt['lookat_psi'][k]: raise RuntimeError('unpaired ' + k)
    metrics = {v: metrics_for(preds[v], 'raw_calibration_unit') for v in VARIANTS}
    for v in VARIANTS:
        pa = [x['prior_direction_angle_degrees'] for x in preds[v] if x['prior_direction_angle_degrees'] is not None]
        metrics[v]['prior_direction_angle_deg'] = dict(n=len(pa), mean=float(np.mean(pa)), median=float(np.median(pa)), outside_12deg=float(np.mean(np.array(pa) > 12)))
    result = dict(fold=fold, metrics=metrics, checkpoints=ckpt,
                  paired_3d=paired(preds['baseline'], preds['lookat_psi'], 'distance_3d'),
                  paired_angle=paired(preds['baseline'], preds['lookat_psi'], 'angle_degrees'),
                  GT_policy='3D/eye GT read here only', units_verified=False)
    if fold == 'Kitchen':
        a0 = {x['sample_id']: x for x in read_jsonl(A0 / 'evaluation/predictions_uniform.jsonl')}
        diffs = [float(np.linalg.norm(np.array(x['gaze_xyz']) - np.array(a0[x['sample_id']]['gaze_xyz']))) for x in preds['baseline'] if x['sample_id'] in a0]
        result['a0_reproduction'] = dict(n=len(diffs), max_xyz_difference=max(diffs), mean_xyz_difference=float(np.mean(diffs)))
    atomic_json(d / 'metrics.json', result); print('EVALUATION', fold, json.dumps(result)[:3000], flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['directions', 'setup', 'smoke', 'train', 'evaluate'])
    p.add_argument('--fold', choices=FOLDS); p.add_argument('--variant', choices=VARIANTS); a = p.parse_args()
    if a.stage == 'directions': build_directions()
    elif a.stage == 'setup': setup(a.fold)
    elif a.stage == 'smoke': smoke(a.fold)
    elif a.stage == 'train': train(a.fold, a.variant)
    else: evaluate(a.fold)


if __name__ == '__main__':
    main()
