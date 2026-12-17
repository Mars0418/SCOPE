"""Four-fold, single-seed (42) experiment: lookat_psi + eye line-of-sight transmittance features.

Identical to direction_swap_4fold lookat_psi seed 42 (split, direction, queries, jitter, order, loss,
optimizer, early stopping, A0 init) except LOSRayMarchingDecoder (3 zero-initialised extra input channels).
Paired against the existing lookat_psi seed-42 predictions. GT 2D/inout train; 3D/eye GT only in evaluate.
"""
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
import torch
from . import direction_swap_experiment as ds
from . import direction_swap_4fold as f4
from .training import read_jsonl, atomic_json, file_hash, seed_everything, run_epoch
from .evaluation import metrics_for
from .model_los import LOSRayMarchingDecoder, LOS_MARGIN, LOS_TEMPERATURE

ROOT = ds.ROOT
OUT = ROOT / 'outputs/los_4fold_v1'
FOLDS = f4.FOLDS
SEED = 42
VARIANT = 'lookat_psi'      # direction/queries used by the dataset
NAME = 'lookat_psi_los'
INIT = OUT / 'initial_state_los_seed42.pt'


def make_init():
    base = torch.load(f4.init_path(SEED), map_location='cpu', weights_only=True)
    model = LOSRayMarchingDecoder.from_base_state(base['state_dict'], base['model_arguments'])
    OUT.mkdir(parents=True, exist_ok=True)
    if not INIT.exists():
        torch.save({'state_dict': model.state_dict(), 'model_arguments': base['model_arguments'], 'seed': SEED,
                    'base_initial_sha256': file_hash(f4.init_path(SEED)), 'los_margin': LOS_MARGIN,
                    'los_temperature': LOS_TEMPERATURE, 'points_per_ray': 48}, INIT)
    atomic_json(OUT / 'init.json', dict(path=str(INIT), sha256=file_hash(INIT), base=str(f4.init_path(SEED)),
                                        base_sha256=file_hash(f4.init_path(SEED))))


def load_model(path):
    c = torch.load(path, map_location='cpu', weights_only=True)
    m = LOSRayMarchingDecoder(points_per_ray=48, **c['model_arguments']); m.load_state_dict(c['state_dict'])
    return m, c


def run_dir(fold):
    return OUT / fold / f'seed{SEED}' / NAME


def train(fold):
    d = run_dir(fold); d.mkdir(parents=True, exist_ok=True)
    if (d / 'run.json').exists() and json.loads((d / 'run.json').read_text())['status'] == 'complete': return
    cfg = ds.configuration(fold); seed_everything(SEED); rows = ds.rows_for(fold); labels = ds.train_labels()
    training = [r for r in rows if r['split'] == 'train']; validation = [r for r in rows if r['split'] == 'val']
    td, vd = f4.Dataset(training, VARIANT, labels, SEED), f4.Dataset(validation, VARIANT, labels, SEED)
    model, init = load_model(INIT); model = model.cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['optimizer']['learning_rate'])
    start = time.time(); best = float('inf'); bad = 0; history = []; first = 1
    if (d / 'last.pt').exists():
        c = torch.load(d / 'last.pt', map_location='cpu', weights_only=False)
        model.load_state_dict(c['state_dict']); optimizer.load_state_dict(c['optimizer'])
        best, bad, history, first = c['best'], c['bad'], c['history'], c['epoch'] + 1
    for epoch in range(first, cfg['optimizer']['epochs'] + 1):
        order = np.random.default_rng(SEED + epoch).permutation(len(training)); td.set_epoch(epoch, True); vd.set_epoch(0, False)
        tr = run_epoch(model, td, order, 'cuda', cfg, optimizer)
        with torch.no_grad(): va = run_epoch(model, vd, np.arange(len(validation)), 'cuda', cfg)
        entry = dict(epoch=epoch, train=tr, val=va, seconds=time.time() - start,
                     order_sha256=hashlib.sha256('\n'.join(training[i]['sample_id'] for i in order).encode()).hexdigest())
        history.append(entry); print(json.dumps(entry), flush=True)
        info = dict(state_dict=model.state_dict(), model_arguments=init['model_arguments'], variant=NAME, fold=fold, seed=SEED, epoch=epoch,
                    val_loss=va['loss'], manifest_sha256=file_hash(ds.fold_dir(fold) / 'manifest.jsonl'), initial_sha256=file_hash(INIT))
        if va['loss'] < best:
            best, bad = va['loss'], 0; torch.save(info, d / 'best.pt.tmp'); (d / 'best.pt.tmp').replace(d / 'best.pt')
        else:
            bad += 1
        torch.save(dict(info, optimizer=optimizer.state_dict(), best=best, bad=bad, history=history), d / 'last.pt.tmp'); (d / 'last.pt.tmp').replace(d / 'last.pt')
        atomic_json(d / 'history.json', history)
        atomic_json(d / 'run.json', dict(status='training', fold=fold, seed=SEED, variant=NAME, epoch=epoch, best_validation_loss=best,
                                        train_samples=len(training), val_samples=len(validation), seconds=time.time() - start))
        if bad >= cfg['optimizer']['patience']: break
    r = json.loads((d / 'run.json').read_text()); r['status'] = 'complete'; atomic_json(d / 'run.json', r)


def evaluate(fold):
    out = OUT / fold / f'seed{SEED}' / 'evaluation'; out.mkdir(parents=True, exist_ok=True); seed_everything(42)
    rows = [r for r in ds.rows_for(fold) if r['split'] == 'test']
    gt2 = {r['sample_id']: r for r in read_jsonl(ds.V2 / 'labels2d.jsonl')}
    gt3 = {r['sample_id']: r for r in read_jsonl(ds.V2 / 'evaluation_only.jsonl')}
    model, c = load_model(run_dir(fold) / 'best.pt'); model = model.cuda().eval()
    dset = f4.Dataset(rows, VARIANT, None, SEED); preds = []
    with torch.no_grad():
        for off in range(0, len(rows), 8):
            idx = list(range(off, min(off + 8, len(rows)))); inp, _, _ = dset.batch(idx, 'cuda'); res = model(inp)
            if not torch.isfinite(res['gaze_xyz_m']).all(): raise RuntimeError('nonfinite evaluation')
            for b, j in enumerate(idx):
                r = rows[j]; sid = r['sample_id']; lab = gt3.get(sid, {})
                target, eye = ds.valid_point(lab.get('target_3d', {})), ds.valid_point(lab.get('eye_3d', {}))
                xyz = res['gaze_xyz_m'][b].cpu().numpy(); uv = res['reprojected_uv'][b].cpu().numpy(); prob = res['inout_probability'][b].cpu().numpy()
                angle = radial = None
                if target is not None and eye is not None:
                    angle = ds.angle_deg(xyz - eye, target - eye); radial = float(np.linalg.norm(xyz - eye) - np.linalg.norm(target - eye))
                views = []
                for i, v in enumerate(r['views']):
                    l = gt2[sid]; ok = bool(l['location_valid'][i])
                    views.append(dict(camera=v['camera'], predicted_uv=uv[i].tolist(),
                                      distance_2d=float(np.linalg.norm(uv[i] - np.asarray(l['uv'][i]))) if ok else None,
                                      inout_valid=bool(l['inout_valid'][i]), inout_gt=l['inout'][i], inout_probability=float(prob[i]),
                                      head_visible=v['head_bbox_xyxy'] is not None))
                preds.append(dict(sample_id=sid, scene=r['scene'], seed=SEED, variant=NAME, gaze_xyz=xyz.tolist(),
                                  distance_3d=None if target is None else float(np.linalg.norm(xyz - target)),
                                  angle_degrees=angle, radial_error=radial, views=views))
    (out / f'predictions_{NAME}.jsonl').write_text(''.join(json.dumps(x) + '\n' for x in preds))
    ref = {x['sample_id']: x for x in read_jsonl(f4.OUT4 / fold / f'seed{SEED}' / 'evaluation' / 'predictions_lookat_psi.jsonl')}
    ref_rows = [ref[x['sample_id']] for x in preds]
    m = metrics_for(preds, 'raw_calibration_unit'); m_ref = metrics_for(ref_rows, 'raw_calibration_unit')
    result = dict(fold=fold, seed=SEED, metrics={NAME: m, 'lookat_psi_seed42': m_ref},
                  checkpoint=dict(epoch=c['epoch'], val_loss=c['val_loss'], initial_sha256=c['initial_sha256'], manifest_sha256=c['manifest_sha256']),
                  paired_3d=ds.paired(ref_rows, preds, 'distance_3d'),
                  note='paired_3d = lookat_psi_los minus lookat_psi (same seed 42, same split/queries)', units_verified=False)
    atomic_json(out / 'metrics.json', result)
    print('EVAL', fold, round(m['distance_3d']['mean'], 3), 'ref', round(m_ref['distance_3d']['mean'], 3), flush=True)


def main():
    p = argparse.ArgumentParser(); p.add_argument('stage', choices=['init', 'train', 'evaluate', 'task'])
    p.add_argument('--fold', choices=FOLDS); p.add_argument('--tasks'); p.add_argument('--index', type=int); a = p.parse_args()
    if a.stage == 'init': make_init()
    elif a.stage == 'train': train(a.fold)
    elif a.stage == 'evaluate': evaluate(a.fold)
    else:
        parts = Path(a.tasks).read_text().splitlines()[a.index].split()
        {'train': train, 'evaluate': evaluate}[parts[0]](parts[1])


if __name__ == '__main__':
    main()
