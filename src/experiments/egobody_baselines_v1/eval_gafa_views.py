"""GAFA per-view outputs (views.jsonl from GAFA evaluate(): world_direction + kappa per view) under protocol.py.
primary = primary view; min = per-frame min over views; kappa = paper eq.6 normalize(sum kappa_i d_i);
equal = normalize(mean d_i). Usage: eval_gafa_views.py <views.jsonl> <name>  -> outputs/egobody_baselines_v1/gafa/<name>.json"""
import json, sys
from collections import defaultdict
import numpy as np
from protocol import OUT, load, grouped, angle_deg, COLS

def main(path, name):
    mains = load(); gt = {m['sample_id']: m['gaze_vec'] for m in mains}
    V = {}; by = defaultdict(list)
    for l in open(path):
        r = json.loads(l); d = np.asarray(r['world_direction'], float); d /= np.linalg.norm(d)
        V[(r['sample_id'], r['camera'])] = d; by[r['sample_id']].append((d, float(r['kappa'])))
    prim = {m['main_id']: angle_deg(V[(m['sample_id'], m['primary'])], m['gaze_vec']) for m in mains if (m['sample_id'], m['primary']) in V}
    fmin = {s: min(angle_deg(d, gt[s]) for d, _ in v) for s, v in by.items() if s in gt}
    kap = {s: sum(k * d for d, k in v) for s, v in by.items()}
    eq = {s: sum(d for d, _ in v) for s, v in by.items()}
    res = dict(primary=grouped(mains, prim),
               min_over_views=grouped(mains, {m['main_id']: fmin.get(m['sample_id']) for m in mains}),
               kappa=grouped(mains, {m['main_id']: angle_deg(kap[m['sample_id']], m['gaze_vec']) for m in mains if m['sample_id'] in kap}),
               equal=grouped(mains, {m['main_id']: angle_deg(eq[m['sample_id']], m['gaze_vec']) for m in mains if m['sample_id'] in eq}))
    cov = dict(views=len(V), frames=len(by), main_views=len(mains), main_views_with_pred=len(prim))
    (OUT / 'gafa').mkdir(parents=True, exist_ok=True)
    json.dump(dict(source=str(path), results=res, coverage=cov, columns=COLS), open(OUT / 'gafa' / f'{name}.json', 'w'), indent=1)
    for k, r in res.items(): print(name, k.ljust(15), ' '.join('%7.2f' % r[c]['value'] if r[c]['value'] is not None else '     NA' for c in COLS))
    print(json.dumps(cov))

if __name__ == '__main__': main(sys.argv[1], sys.argv[2])
