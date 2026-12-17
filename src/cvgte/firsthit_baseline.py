"""E1: zero-training geometric baseline. Gaze ray from the input-derived eye along a fused
direction, marched through cached per-frame depth; prediction = first surface hit. No learned
parameter, no GT used for prediction (except the explicitly labelled oracle_gt_direction diagnostic).

Pre-registered primary (2026-10-10, before any E1 result): direction=lookat_psi, depth=pi3x, rule=carving.
Rules on each marched point, over cameras that observe it (in frame, z>0, valid depth D):
  free_c = z < D*(1-TAU)
  carving : hit if observed by >=1 camera and free in none   (occluders never vote 'free')
  majority: hit if observed by >=1 camera and non-free in >= half of observers
Start distance = max(A0 lower bound, input-derived head diameter); end = A0 eye-centred P95 bound.
No hit -> end point (flagged). Hit refined (<=24 steps) to the first later point where near-surface observers' median relative residual >= 0.
"""
import argparse, json
from pathlib import Path
import numpy as np
from .training import read_jsonl, atomic_json, file_hash
from .evaluation import valid_point, metrics_for
from .direction_lookat import angle_deg, unit

ROOT = Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project')
A0 = ROOT / 'outputs/surface_sampling_gt_pi3x/full'
V2 = ROOT / 'outputs/mvgt_preprocessed_full_v2'
SWAP = ROOT / 'outputs/direction_swap_v1'
OUT = ROOT / 'outputs/e1_firsthit_v1'
SCENES = ['Commons', 'Kitchen', 'Lab', 'Shop']
TAU = .03
STEPS = 480
REFINE = 24
DIRECTIONS = ['original', 'lookat_psi', 'oracle_gt_direction']
DEPTHS = ['pi3x', 'mapanything']
RULES = ['carving', 'majority']  # pre-registered; 'carving_surface' is a labelled post-hoc variant
PRIMARY = ('lookat_psi', 'pi3x', 'carving')


def project(points, K, RT):
    cam = np.einsum('cij,qj->cqi', RT[:, :, :3], points) + RT[:, None, :, 3]
    z = cam[..., 2]
    pix = np.einsum('cij,cqj->cqi', K, cam)
    with np.errstate(divide='ignore', invalid='ignore'):
        uv = pix[..., :2] / pix[..., 2:3]
    return uv, z


def head_diameter(views, RT, eye):
    sizes = []
    for i, v in enumerate(views):
        if v['head_bbox_xyxy'] is None: continue
        x1, y1, x2, y2 = v['head_bbox_xyxy']; f = float(v['K'][0][0])
        z = float(np.asarray(RT[i, :, :3]) @ eye @ [0, 0, 1] + RT[i, 2, 3])
        if z > 0: sizes.append((x2 - x1) * z / f)
    return float(np.median(sizes)) if sizes else 0.


def march(eye, direction, start, end, depth, valid, K, RT, hw, rule, tau=TAU, steps=STEPS):
    t = np.linspace(start, end, steps)
    pts = eye[None] + t[:, None] * direction[None]
    uv, z = project(pts, K, RT)
    h, w = hw
    with np.errstate(invalid='ignore'):
        inside = np.isfinite(uv).all(-1) & (z > 0) & (uv[..., 0] >= 0) & (uv[..., 0] < w) & (uv[..., 1] >= 0) & (uv[..., 1] < h)
    px = np.where(inside, np.floor(np.nan_to_num(uv[..., 0])).astype(int), 0).clip(0, w - 1)
    py = np.where(inside, np.floor(np.nan_to_num(uv[..., 1])).astype(int), 0).clip(0, h - 1)
    cams = np.arange(len(K))[:, None]
    D = depth[cams, py, px]; ok = inside & valid[cams, py, px] & (D > 0)
    free = ok & (z < D * (1 - tau))
    observed = ok.sum(0); nonfree = (ok & ~free).sum(0)
    if rule == 'carving': hit = (observed >= 1) & (free.sum(0) == 0)
    elif rule == 'majority': hit = (observed >= 1) & (2 * nonfree >= observed)
    elif rule == 'carving_surface':
        # Post-hoc (added after the Shop E1 result): a hit must be ON a surface seen by some camera,
        # not merely hidden behind an occluder in the only observing camera(s).
        with np.errstate(invalid='ignore', divide='ignore'):
            rel0 = np.where(ok, (z - D) / D, np.nan)
        on_surface = (ok & (rel0 >= -tau) & (rel0 <= 2 * tau)).any(0)
        hit = (observed >= 1) & (free.sum(0) == 0) & on_surface
    else: raise ValueError(rule)
    idx = np.flatnonzero(hit)
    if not len(idx):
        return pts[-1], dict(hit=False, t=float(t[-1]), observed_fraction=float((observed > 0).mean()))
    k = int(idx[0]); j = k
    with np.errstate(invalid='ignore', divide='ignore'):
        rel = np.where(ok, (z - D) / D, np.nan)
    near = ok[:, k] & (rel[:, k] >= -tau) & (rel[:, k] <= 2 * tau)  # observers whose surface caused the hit
    if near.any():
        for m in range(k, min(k + REFINE, steps)):
            col = rel[near, m]
            if np.isfinite(col).any() and np.nanmedian(col) >= 0:
                j = m; break
    return pts[j], dict(hit=True, t=float(t[j]), first_index=k, observed_fraction=float((observed > 0).mean()))


def rows_all():
    rows = []
    for s in SCENES:
        rows += read_jsonl(A0 / 'shards' / s / 'manifest.jsonl')
    return rows


def run(rules=RULES, directions_used=DIRECTIONS):
    directions = {x['sample_id']: x for x in read_jsonl(SWAP / 'directions.jsonl')}
    gt2 = {r['sample_id']: r for r in read_jsonl(V2 / 'labels2d.jsonl')}
    gt3 = {r['sample_id']: r for r in read_jsonl(V2 / 'evaluation_only.jsonl')}
    preds = {(d, g, r): [] for d in directions_used for g in DEPTHS for r in rules}
    for n, row in enumerate(rows_all()):
        sid = row['sample_id']
        with np.load(row['cache_path']) as a:
            K, RT, hw = a['K'].astype(float), a['RT'].astype(float), a['image_hw'][0].astype(int)
            eye = a['eye_xyz_m'].astype(float); lo, hi = map(float, a['distance_interval_m'])
            maps = {'pi3x': (a['depth_m'], a['depth_valid'])}
        with np.load(row['feature_cache_path']) as f:
            maps['mapanything'] = (f['depth_m'], f['depth_valid'])
        lab = gt3.get(sid, {}); target = valid_point(lab.get('target_3d', {})); geye = valid_point(lab.get('eye_3d', {}))
        start = max(lo, head_diameter(row['views'], RT, eye))
        dirs = {'original': np.asarray(directions[sid]['original'], float), 'lookat_psi': np.asarray(directions[sid]['lookat_psi'], float)}
        if target is not None: dirs['oracle_gt_direction'] = unit(target - eye)  # diagnostic only (GT)
        for dname, dvec in dirs.items():
            if dname not in directions_used: continue
            for g in DEPTHS:
                depth, valid = maps[g]
                for rule in rules:
                    xyz, info = march(eye, unit(dvec), start, max(hi, start * 1.01), depth.astype(float), valid.astype(bool), K, RT, hw, rule)
                    uv, z = project(xyz[None], K, RT); uvn = uv[:, 0] / hw[::-1]
                    inside = (z[:, 0] > 0) & (uvn >= 0).all(-1) & (uvn <= 1).all(-1)
                    views = []
                    for i, v in enumerate(row['views']):
                        l = gt2[sid]; okv = bool(l['location_valid'][i])
                        views.append(dict(camera=v['camera'], predicted_uv=uvn[i].tolist(),
                                          distance_2d=float(np.linalg.norm(uvn[i] - np.asarray(l['uv'][i]))) if okv else None,
                                          inout_valid=bool(l['inout_valid'][i]), inout_gt=l['inout'][i],
                                          inout_probability=float(inside[i]), head_visible=v['head_bbox_xyxy'] is not None))
                    preds[(dname, g, rule)].append(dict(sample_id=sid, scene=row['scene'], gaze_xyz=xyz.tolist(),
                        distance_3d=None if target is None else float(np.linalg.norm(xyz - target)),
                        angle_degrees=None if (target is None or geye is None) else angle_deg(xyz - geye, target - geye),
                        radial_error=None if target is None else float(np.linalg.norm(xyz - eye) - np.linalg.norm(target - eye)),
                        start=start, end=hi, views=views, **info))
        if n % 200 == 0: print('E1', n, sid, flush=True)
    return preds


def summarise(preds):
    test_sets = {}
    for fold in ['Kitchen', 'Shop']:
        p = SWAP / fold / 'manifest.jsonl'
        if p.exists(): test_sets[fold] = {r['sample_id'] for r in read_jsonl(p) if r['split'] == 'test'}
    out = {}
    for key, rows in preds.items():
        name = '/'.join(key); out[name] = {}
        for scene in SCENES:
            sel = [r for r in rows if r['scene'] == scene]
            if scene in test_sets: sel = [r for r in sel if r['sample_id'] in test_sets[scene]]
            m = metrics_for(sel, 'raw_calibration_unit')
            rad = [abs(r['radial_error']) for r in sel if r['radial_error'] is not None]
            m['hit_rate'] = float(np.mean([r['hit'] for r in sel])) if sel else None
            m['abs_radial_error_mean'] = float(np.mean(rad)) if rad else None
            m['row_set'] = 'direction_swap test manifest' if scene in test_sets else 'all A0 shard rows (input-valid)'
            out[name][scene] = m
    return out


def main():
    global OUT
    p = argparse.ArgumentParser(); p.add_argument('--rules', nargs='+', default=RULES); p.add_argument('--out', type=Path, default=OUT)
    a = p.parse_args(); OUT = a.out; OUT.mkdir(parents=True, exist_ok=True)
    preds = run(a.rules)
    for key, rows in preds.items():
        (OUT / ('predictions_' + '__'.join(key) + '.jsonl')).write_text(''.join(json.dumps(r) + '\n' for r in rows))
    result = dict(primary='/'.join(PRIMARY), rules=list(a.rules), tau=TAU, steps=STEPS, metrics=summarise(preds),
                  source_sha256=file_hash(Path(__file__)), directions_sha256=file_hash(SWAP / 'directions.jsonl'),
                  note='No trained parameters. oracle_gt_direction uses 3D GT and is a diagnostic, not a method.',
                  units_verified=False)
    atomic_json(OUT / 'metrics.json', result)
    print(json.dumps({k: {s: (v[s]['distance_3d']['mean'], v[s]['hit_rate']) for s in SCENES} for k, v in result['metrics'].items()}, indent=1), flush=True)


if __name__ == '__main__':
    main()
