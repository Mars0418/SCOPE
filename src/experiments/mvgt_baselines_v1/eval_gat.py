"""GaT (frozen, existing caches; no model rerun) + GaT+W1 + MVDir angular error under the MVGT pair protocol.
Per-view GaT: camera_directions_gat from mvgt_preprocessed_full_v2 feature caches, look-at corrected
(direction_lookat: crop-centre ray of the undistorted head box, GAT_BASIS) -> world via R^T.
primary: pair error uses the primary view's own prediction. min: per frame, min error over all views with a
GaT prediction (oracle view choice), assigned to every pair of that frame. W1/MVDir are frame-level fused
directions (identical for all primary views of a frame). Reference eye = triangulated eye (official)."""
import json, sys
import numpy as np
sys.path.insert(0, '/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project/src')
from cvgte.direction_lookat import lookat_rotation, crop_centre_ray, GAT_BASIS, unit
from protocol import ROOT, OUT, FOLDS, load_pairs, grouped, angle_values, angle_deg, macro

def gat_views():
    D = {}
    for s in FOLDS:
        for l in open(ROOT / f'outputs/surface_sampling_gt_pi3x/full/shards/{s}/manifest.jsonl'):
            r = json.loads(l)
            with np.load(r['feature_cache_path']) as f:
                gat, head, RT = f['camera_directions_gat'], f['head_available'], f['RT'].astype(float)
            ids = np.flatnonzero(head)
            assert len(ids) == len(gat)
            for j, i in enumerate(ids):
                v = r['views'][i]; R = RT[i, :, :3]
                D[(r['sample_id'], v['camera'])] = R.T @ (lookat_rotation(crop_centre_ray(v)) @ (GAT_BASIS @ unit(gat[j])))
    return D

def main():
    G = gat_views()
    W1 = {}
    for s in FOLDS:
        for p in (ROOT / f'outputs/mvgt_factorial_v1/{s}/inputs').glob(f'{s}__*.npz'):
            with np.load(p) as z: W1[p.stem.replace('__', '/')] = z['direction_world'].astype(float)
    MV = {seed: {} for seed in (42, 43)}
    for s in FOLDS:
        for seed in MV:
            for l in open(ROOT / f'outputs/mv_direction_fusion_v1/runs/{s}/geo/seed{seed}/predictions.jsonl'):
                q = json.loads(l); MV[seed][q['sid']] = np.array(q['dir_world'])
    res, cov = {}, {}
    for s in FOLDS:
        pairs = load_pairs(s)
        fmin = {}
        for p in pairs:
            if p['gaze_vec_world'] is None: continue
            errs = [angle_deg(G[(p['sample_id'], c)], p['gaze_vec_world']) for c in [f'Cam{k}' for k in range(1, 7)] if (p['sample_id'], c) in G]
            if errs: fmin[p['sample_id']] = min(errs)
        methods = {
            'GaT_primary': angle_values(pairs, lambda p: G.get((p['sample_id'], p['primary']))),
            'GaT_min_over_views': [fmin.get(p['sample_id']) if p['gaze_vec_world'] else None for p in pairs],
            'GaT+W1': angle_values(pairs, lambda p: W1.get(p['sample_id'])),
            'MVDir_seed42': angle_values(pairs, lambda p: MV[42].get(p['sample_id'])),
            'MVDir_seed43': angle_values(pairs, lambda p: MV[43].get(p['sample_id'])),
        }
        valid = [p for p in pairs if p['gaze_vec_world']]
        cov[s] = {m: dict(pairs_with_pred=sum(v is not None for v in vals), angle_valid_pairs=len(valid)) for m, vals in methods.items()}
        res[s] = {m: grouped(pairs, vals, 'angle') for m, vals in methods.items()}
    out = dict(per_fold=res, macro={m: macro({s: res[s][m] for s in FOLDS}) for m in res[FOLDS[0]]}, coverage=cov)
    (OUT / 'gat').mkdir(parents=True, exist_ok=True)
    json.dump(out, open(OUT / 'gat' / 'angles.json', 'w'), indent=1)
    cols = ['head+_tgt+', 'head+_tgt-', 'head-_tgt+', 'head-_tgt-', 'overall']
    print('method | ' + ' | '.join(cols))
    for m, r in out['macro'].items(): print(m, ' | '.join(f'{r[c]:.2f}' if r[c] is not None else 'NA' for c in cols))
    print(json.dumps(cov, indent=0))

if __name__ == '__main__': main()
