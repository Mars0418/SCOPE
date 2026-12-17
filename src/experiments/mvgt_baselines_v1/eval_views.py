"""Shared angular evaluation for per-view direction methods (zero-shot).
primary: pair uses the primary view's prediction (views without prediction -> pair dropped; coverage reported).
min: per frame, min error over all views with a prediction. Also reported on the common subset where both the
method and GaT have a primary-view prediction (fair comparison), and GaT restricted to the same subset.
UniGaze sign: dir = -R^-1 pitchyaw_to_vector(pred), following the official demo, which draws the gaze as
face_centre + pred_vec * (-112*1.5) (gaze points opposite to pitchyaw_to_vector)."""
import json, sys
from collections import Counter
import numpy as np
from protocol import OUT, FOLDS, load_pairs, grouped, angle_deg, macro
from eval_gat import gat_views

SIGN = {'unigaze': -1.0}

def load_method(name):
    D, status = {}, {}
    for l in open(OUT / name / 'views.jsonl'):
        r = json.loads(l); k = tuple(r['key']); status[k] = r['status']
        if r['status'] == 'ok':
            D[k] = SIGN.get(name, 1.0) * np.array(r['dir_world'], float)
    return D, status

def evaluate(name):
    M, status = load_method(name); G = gat_views()
    res, cov = {}, {}
    for s in FOLDS:
        pairs = load_pairs(s)
        def fmin(D):
            out = {}
            for p in pairs:
                if p['gaze_vec_world'] is None or p['sample_id'] in out: continue
                e = [angle_deg(D[(p['sample_id'], f'Cam{c}')], p['gaze_vec_world']) for c in range(1, 7) if (p['sample_id'], f'Cam{c}') in D]
                out[p['sample_id']] = min(e) if e else None
            return out
        mm = fmin(M)
        prim = lambda D: [angle_deg(D[(p['sample_id'], p['primary'])], p['gaze_vec_world'])
                          if p['gaze_vec_world'] and (p['sample_id'], p['primary']) in D else None for p in pairs]
        mp, gp = prim(M), prim(G)
        both = [a is not None and b is not None for a, b in zip(mp, gp)]
        vals = {f'{name}_primary': mp,
                f'{name}_min_over_views': [mm.get(p['sample_id']) if p['gaze_vec_world'] else None for p in pairs],
                f'{name}_primary_common': [a if ok else None for a, ok in zip(mp, both)],
                'GaT_primary_common': [b if ok else None for b, ok in zip(gp, both)]}
        valid = [p for p in pairs if p['gaze_vec_world']]
        cov[s] = dict(angle_valid_main_views=len({p['main_id'] for p in valid}),
                      main_views_with_pred=len({p['main_id'] for p, v in zip(pairs, mp) if v is not None}),
                      frames_angle_valid=len({p['sample_id'] for p in valid}),
                      frames_with_any_pred=sum(v is not None for v in mm.values()))
        res[s] = {m: grouped(pairs, v, 'angle') for m, v in vals.items()}
    out = dict(per_fold=res, macro={m: macro({s: res[s][m] for s in FOLDS}) for m in res[FOLDS[0]]}, coverage=cov,
               view_status=dict(Counter(status.values())))
    json.dump(out, open(OUT / name / 'angles.json', 'w'), indent=1)
    cols = ['head+_tgt+', 'head+_tgt-', 'head-_tgt+', 'head-_tgt-', 'overall']
    for m, r in out['macro'].items(): print(m.ljust(28), ' '.join(f'{r[c]:6.2f}' if r[c] is not None else '    NA' for c in cols))
    print(json.dumps(cov)); print(out['view_status'])

if __name__ == '__main__': evaluate(sys.argv[1])
