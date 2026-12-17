"""A3_pseudo: A3 (A1 direction + surface-near sampling) trained with Gaze-LLE pseudo labels only (no GT anywhere in
training or model selection), i.e. the supervision condition of O (Self-MVGTE). Plus A0_pseudo (A0 direction +
uniform sampling, cached pseudo filter) as a calibration of our pipeline against O's Table 5 'original Gaze-LLE'.

Pseudo labels (from the v2 cache, original Gaze-LLE ViT-L/14 in/out, computed once at preprocessing):
  uv = heatmap argmax per head-visible view; inout = Gaze-LLE in/out probability (soft BCE target), valid = head box.
  location_valid = head box & inout >= 0.5 & angle(projected gaze direction from the input eye, eye->pseudo point) <= 30 deg
  (O uses the same 30 deg filter with its multi-view direction). A3_pseudo filters with the A1 direction; A0_pseudo keeps
  the cached filter (A0 direction).
Rows: every input-valid row of the fold (train/val are NOT filtered by GT availability). Split rule unchanged.
Test evaluation reads GT exactly as before. Seeds 42-46 for A3_pseudo; seed 42 for A0_pseudo.
"""
import argparse, hashlib, json, time
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from . import direction_swap_experiment as ds
from . import direction_swap_4fold as f4
from . import a3_surface_experiment as a3
from .training import read_jsonl, atomic_json, file_hash, seed_everything, run_epoch
from .model import RayMarchingDecoder, camera_project, sample_maps
from .evaluation import metrics_for
from .direction_lookat import unit

ROOT = ds.ROOT
OUT = ROOT / 'outputs/a3_pseudo_4fold_v1'
FOLDS = f4.FOLDS
VARIANTS = {'A3_pseudo': dict(direction='lookat_psi', sampling='surface'), 'A0_pseudo': dict(direction='baseline', sampling='uniform')}
FILTER_DEG = 30.0
IN_THRESHOLD = 0.5


def project(p, K, RT):
    c = RT[:, :, :3] @ p + RT[:, :, 3]; h = (K @ c[..., None])[..., 0]
    return h[:, :2] / h[:, 2:3], c[:, 2]


def build_labels():
    OUT.mkdir(parents=True, exist_ok=True)
    for variant, spec in VARIANTS.items():
        rows, stats = [], dict(location_views=0, inout_views=0, samples_with_location=0)
        for r in ds.shard_rows():
            with np.load(r['feature_cache_path']) as f:
                uv, inout, head = f['pseudo_uv'].astype(float), f['pseudo_inout'].astype(float), f['head_available'].astype(bool)
                cached_valid = f['pseudo_location_valid'].astype(bool)
            if spec['direction'] == 'baseline':
                valid = cached_valid
            else:
                a = ds.scene_input(r, 'lookat_psi'); eye, d = a['eye_xyz_m'].astype(float), unit(a['direction_world'].astype(float))
                K, RT, scale, size = a['K'].astype(float), a['RT'].astype(float), float(a['scene_scale_m']), float(a['image_hw'][0, 0])
                p0, z0 = project(eye, K, RT); p1, z1 = project(eye + .01 * scale * d, K, RT)
                valid = head & (inout >= IN_THRESHOLD)
                for i in range(6):
                    va, vb = p1[i] - p0[i], uv[i] * size - p0[i]
                    if z0[i] > 0 and z1[i] > 0 and np.linalg.norm(va) > 1e-6 and np.linalg.norm(vb) > 1e-6:
                        ang = np.degrees(np.arccos(np.clip(va @ vb / np.linalg.norm(va) / np.linalg.norm(vb), -1, 1)))
                        valid[i] &= ang <= FILTER_DEG
            rows.append(dict(sample_id=r['sample_id'], uv=np.where(valid[:, None], uv, 0.).tolist(), location_valid=valid.tolist(),
                             inout=np.where(head, inout, 0.).tolist(), inout_valid=head.tolist(), source='Gaze-LLE original (pseudo)'))
            stats['location_views'] += int(valid.sum()); stats['inout_views'] += int(head.sum()); stats['samples_with_location'] += int(valid.any())
        (OUT / f'pseudo_labels_{variant}.jsonl').write_text(''.join(json.dumps(x) + '\n' for x in rows))
        atomic_json(OUT / f'pseudo_labels_{variant}.json', dict(stats, rows=len(rows), sha256=file_hash(OUT / f'pseudo_labels_{variant}.jsonl'),
                                                                GT_input=False, filter_deg=FILTER_DEG, in_threshold=IN_THRESHOLD, **spec))
        print(variant, stats, flush=True)


@lru_cache(maxsize=2)
def labels(variant):
    return {x['sample_id']: x for x in read_jsonl(OUT / f'pseudo_labels_{variant}.jsonl')}


def dataset(rows, variant, lab, seed):
    if VARIANTS[variant]['sampling'] == 'surface':
        return a3.Dataset(rows, 'lookat_psi', lab, seed)
    return f4.Dataset(rows, 'baseline', lab, seed)


def setup():
    """All input-valid rows per fold (no GT-based filtering); eligibility under both variants' test queries."""
    for fold in FOLDS:
        cfg = ds.configuration(fold); rows = ds.shard_rows(); val = ds.validation_subjects(cfg, rows); kept, excluded = [], []
        for r in rows:
            r = dict(r); r['split'] = 'test' if r['scene'] == fold else ('val' if (r['scene'], r['subject']) in val else 'train')
            ok = True
            for variant in VARIANTS:
                x, _, _ = dataset([r], variant, None, 42).batch([0], 'cpu')
                uv, z, valid = camera_project(x['query_xyz_m'], x['K'], x['RT'], x['image_hw'])
                depth = sample_maps(x['depth_m'][:, :, None], uv).squeeze(-1)
                ok &= bool((valid & (depth > 0)).any())
            (kept if ok else excluded).append(r if ok else dict(sample_id=r['sample_id'], reason='no_input_projection'))
        d = OUT / fold; d.mkdir(parents=True, exist_ok=True)
        (d / 'manifest.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in kept))
        gt_rows = {r['sample_id'] for r in ds.rows_for(fold)}
        atomic_json(d / 'protocol.json', dict(fold=fold, counts={s: sum(r['split'] == s for r in kept) for s in ['train', 'val', 'test']},
            excluded=excluded, added_vs_GT_protocol=sorted({r['sample_id'] for r in kept} - gt_rows), manifest_sha256=file_hash(d / 'manifest.jsonl'),
            test_rows_identical_to_GT_protocol=sorted(r['sample_id'] for r in kept if r['split'] == 'test') == sorted(r['sample_id'] for r in ds.rows_for(fold) if r['split'] == 'test'),
            supervision='pseudo only (train + val selection); GT only in evaluate'))
        print('SETUP', fold, json.loads((d / 'protocol.json').read_text())['counts'], flush=True)


def run_dir(fold, variant, seed):
    return OUT / fold / f'seed{seed}' / variant


def train(fold, variant, seed):
    d = run_dir(fold, variant, seed); d.mkdir(parents=True, exist_ok=True)
    if (d / 'run.json').exists() and json.loads((d / 'run.json').read_text())['status'] == 'complete': return
    cfg = ds.configuration(fold); seed_everything(seed); rows = read_jsonl(OUT / fold / 'manifest.jsonl'); lab = labels(variant)
    training = [r for r in rows if r['split'] == 'train']; validation = [r for r in rows if r['split'] == 'val']
    td, vd = dataset(training, variant, lab, seed), dataset(validation, variant, lab, seed)
    ip = f4.init_path(seed); init = torch.load(ip, map_location='cpu', weights_only=True)
    model = RayMarchingDecoder(**init['model_arguments']).cuda(); model.load_state_dict(init['state_dict'])
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['optimizer']['learning_rate'])
    start = time.time(); best = float('inf'); bad = 0; history = []; first = 1
    if (d / 'last.pt').exists():
        c = torch.load(d / 'last.pt', map_location='cpu', weights_only=False)
        model.load_state_dict(c['state_dict']); optimizer.load_state_dict(c['optimizer'])
        best, bad, history, first = c['best'], c['bad'], c['history'], c['epoch'] + 1
    for epoch in range(first, cfg['optimizer']['epochs'] + 1):
        order = np.random.default_rng(seed + epoch).permutation(len(training)); td.set_epoch(epoch, True); vd.set_epoch(0, False)
        tr = run_epoch(model, td, order, 'cuda', cfg, optimizer)
        with torch.no_grad(): va = run_epoch(model, vd, np.arange(len(validation)), 'cuda', cfg)
        history.append(dict(epoch=epoch, train=tr, val=va, seconds=time.time() - start)); print(json.dumps(history[-1]), flush=True)
        info = dict(state_dict=model.state_dict(), model_arguments=init['model_arguments'], variant=variant, fold=fold, seed=seed, epoch=epoch,
                    val_loss=va['loss'], manifest_sha256=file_hash(OUT / fold / 'manifest.jsonl'), initial_sha256=file_hash(ip),
                    labels_sha256=file_hash(OUT / f'pseudo_labels_{variant}.jsonl'), supervision='pseudo')
        if va['loss'] < best:
            best, bad = va['loss'], 0; torch.save(info, d / 'best.pt.tmp'); (d / 'best.pt.tmp').replace(d / 'best.pt')
        else:
            bad += 1
        torch.save(dict(info, optimizer=optimizer.state_dict(), best=best, bad=bad, history=history), d / 'last.pt.tmp'); (d / 'last.pt.tmp').replace(d / 'last.pt')
        atomic_json(d / 'history.json', history)
        atomic_json(d / 'run.json', dict(status='training', fold=fold, seed=seed, variant=variant, epoch=epoch, best_validation_loss=best,
                                        train_samples=len(training), val_samples=len(validation), seconds=time.time() - start, supervision='pseudo'))
        if bad >= cfg['optimizer']['patience']: break
    r = json.loads((d / 'run.json').read_text()); r['status'] = 'complete'; atomic_json(d / 'run.json', r)


def evaluate(fold, variant, seed):
    out = OUT / fold / f'seed{seed}' / 'evaluation'; out.mkdir(parents=True, exist_ok=True); seed_everything(42)
    rows = [r for r in read_jsonl(OUT / fold / 'manifest.jsonl') if r['split'] == 'test']
    gt2 = {r['sample_id']: r for r in read_jsonl(ds.V2 / 'labels2d.jsonl')}
    gt3 = {r['sample_id']: r for r in read_jsonl(ds.V2 / 'evaluation_only.jsonl')}
    c = torch.load(run_dir(fold, variant, seed) / 'best.pt', map_location='cpu', weights_only=True)
    model = RayMarchingDecoder(**c['model_arguments']).cuda(); model.load_state_dict(c['state_dict']); model.eval()
    dset = dataset(rows, variant, None, seed); preds = []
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
                    views.append(dict(camera=v['camera'], predicted_uv=uv[i].tolist(), distance_2d=float(np.linalg.norm(uv[i] - np.asarray(l['uv'][i]))) if ok else None,
                                      inout_valid=bool(l['inout_valid'][i]), inout_gt=l['inout'][i], inout_probability=float(prob[i]), head_visible=v['head_bbox_xyxy'] is not None))
                preds.append(dict(sample_id=sid, scene=r['scene'], seed=seed, variant=variant, gaze_xyz=xyz.tolist(),
                                  distance_3d=None if target is None else float(np.linalg.norm(xyz - target)),
                                  angle_degrees=None if (target is None or eye is None) else ds.angle_deg(xyz - eye, target - eye),
                                  radial_error=None if (target is None or eye is None) else float(np.linalg.norm(xyz - eye) - np.linalg.norm(target - eye)), views=views))
    (out / f'predictions_{variant}.jsonl').write_text(''.join(json.dumps(x) + '\n' for x in preds))
    m = metrics_for(preds, 'raw_calibration_unit'); result = dict(fold=fold, seed=seed, variant=variant, metrics=m, supervision='pseudo',
        checkpoint=dict(epoch=c['epoch'], val_loss=c['val_loss'], labels_sha256=c['labels_sha256']), units_verified=False)
    ref = a3.OUT / fold / f'seed{seed}' / 'evaluation' / 'predictions_A3_surface.jsonl'
    if variant == 'A3_pseudo' and ref.exists():  # same test rows; A3 trained with GT 2D
        rmap = {x['sample_id']: x for x in read_jsonl(ref)}
        result['paired_3d_vs_A3_GT'] = ds.paired([rmap[x['sample_id']] for x in preds], preds, 'distance_3d')
    atomic_json(out / f'metrics_{variant}.json', result)
    print('EVAL', fold, variant, seed, round(m['distance_3d']['mean'], 3), flush=True)


def main():
    p = argparse.ArgumentParser(); p.add_argument('stage', choices=['labels', 'setup', 'task'])
    p.add_argument('--tasks'); p.add_argument('--index', type=int); a = p.parse_args()
    if a.stage == 'labels': build_labels()
    elif a.stage == 'setup': setup()
    else:
        s, fold, variant, seed = Path(a.tasks).read_text().splitlines()[a.index].split()
        {'train': train, 'evaluate': evaluate}[s](fold, variant, int(seed))


if __name__ == '__main__':
    main()
