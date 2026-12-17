"""0-GPU direction baselines on EgoBody under protocol.py (existing caches, no model rerun).
GaT: PCG person_inputs gat_vector_world (37.5 cm box, look-at corrected, world). GaT+W1 / equal: c0500 fused.jsonl.
GAFA zero-shot: gafa_egobody_v1/zero_shot/views.jsonl (per view) and kappa_fusion_v1/zero_shot/events.jsonl (kappa).
primary = the primary view's own prediction; min = per-frame min over that method's views; fused = frame-level."""
import json, hashlib
from collections import defaultdict
import numpy as np
from protocol import ROOT, OUT, load, grouped, angle_deg, COLS
CAMS = ['master', 'sub_1', 'sub_2', 'sub_3', 'sub_4']
PCG = ROOT / 'outputs/person_candidate_gated_v1/full_v1/person_inputs/EgoBody'

def per_view_gat(sids):
    D = {}
    for sid in sids:
        with np.load(PCG / (hashlib.sha256(sid.encode()).hexdigest()[:24] + '.npz')) as z:
            g, ok = z['gat_vector_world'], z['gat_valid']
        for j in np.flatnonzero(ok[:5]): D[(sid, CAMS[j])] = g[j].astype(float)
    return D

def main():
    mains = load(); sids = sorted({m['sample_id'] for m in mains})
    gt = {m['sample_id']: m['gaze_vec'] for m in mains}
    per = {'GaT': per_view_gat(sids)}
    G = {}
    for l in open(ROOT / 'outputs/gafa_egobody_v1/zero_shot/views.jsonl'):
        r = json.loads(l); G[(r['sample_id'], r['camera'])] = np.array(r['world_direction'])
    per['GAFA'] = G
    fused = {'GaT+W1': {}, 'GaT_equal': {}, 'GAFA_kappa': {}}
    for l in open(ROOT / 'outputs/c0500_ray_v1/inputs/EgoBody/fused.jsonl'):
        f = json.loads(l)
        if f['sample_id'] in gt:
            fused['GaT+W1'][f['sample_id']] = np.array(f['direction_world'])
            d = [np.array(x['direction_world']) / np.linalg.norm(x['direction_world']) for x in f['detail']]
            fused['GaT_equal'][f['sample_id']] = np.mean(d, 0)
    for l in open(ROOT / 'outputs/gafa_egobody_v1/kappa_fusion_v1/zero_shot/events.jsonl'):
        f = json.loads(l); fused['GAFA_kappa'][f['sample_id']] = np.array(f['world_direction'])
    out, cov = {}, {}
    for name, D in per.items():
        bysid = defaultdict(list)
        for (sid, c), d in D.items():
            if sid in gt: bysid[sid].append(angle_deg(d, gt[sid]))
        fmin = {sid: min(e) for sid, e in bysid.items()}
        prim = {m['main_id']: angle_deg(D[(m['sample_id'], m['primary'])], m['gaze_vec']) for m in mains if (m['sample_id'], m['primary']) in D}
        out[f'{name}_primary'] = grouped(mains, prim)
        out[f'{name}_min_over_views'] = grouped(mains, {m['main_id']: fmin.get(m['sample_id']) for m in mains})
        cov[name] = dict(main_views=len(mains), main_views_with_pred=len(prim), frames=len(sids), frames_with_pred=len(bysid))
    for name, F in fused.items():
        out[name] = grouped(mains, {m['main_id']: angle_deg(F[m['sample_id']], m['gaze_vec']) for m in mains if m['sample_id'] in F})
        cov[name] = dict(frames_with_pred=sum(s in F for s in sids))
    (OUT / 'directions').mkdir(parents=True, exist_ok=True)
    json.dump(dict(results=out, coverage=cov, columns=COLS), open(OUT / 'directions' / 'angles.json', 'w'), indent=1)
    print('method'.ljust(24), ' '.join(c[:11].rjust(11) for c in COLS))
    for k, r in out.items(): print(k.ljust(24), ' '.join(f"{r[c]['value']:11.2f}" if r[c]['value'] is not None else '         NA' for c in COLS))
    print(json.dumps(cov))

if __name__ == '__main__': main()
