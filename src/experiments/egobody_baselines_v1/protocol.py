"""EgoBody baseline protocol (MVGT-style pairs), egobody-wearer-holdout-10room-v1 test, all 31582 frames.
Primary view = every view with head.input_valid; paired with each other view of the frame (reference).
Per-main-view value = mean over its pairs in the column; column value = mean over main views (MVGT style).
Columns (user-approved 2026-11-05): overall; reference target in-frame / out-of-frame (target_inout of the
reference view); 4 strata of primary-view psi = angle(GT gaze dir, eye->primary camera centre) 0-45/45-90/
90-135/135-180. Reference eye = HoloLens device position proxy; GT = device ray x measured Kinect surface.
Per-main-view records are stored (protocol_main_views.jsonl) so columns can be re-sliced later."""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project')
sys.path.insert(0, str(ROOT / 'src'))
OUT = ROOT / 'outputs/egobody_baselines_v1'
PSI = [(0, 45), (45, 90), (90, 135), (135, 180.001)]
COLS = ['overall', 'ref_tgt_in', 'ref_tgt_out'] + [f'psi_{a}_{int(b)}' for a, b in PSI]

def angle_deg(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    return float(np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1))))

def build():
    from experiments.egobody_storage_v1.dataset import rows, calibration
    mains = []; mid = 0
    for r in rows('test'):
        E = np.array(r['eye_device_master_m']); T = np.array(r['target_xyz_m']); g = T - E
        cal = calibration(r['recording'])['cameras']; V = r['views']; cams = list(V)
        for c1 in cams:
            v = V[c1]
            if not v['head']['input_valid']: continue
            C = np.asarray(cal[c1]['rgb_to_master'], float)[:3, 3]
            wh = v['image_wh_px']; uv = v['gaze_target']['uv_undistorted_px']
            mains.append(dict(main_id=mid, sample_id=r['sample_id'], room=r['room'], primary=c1,
                psi=angle_deg(g, C - E), tgt_in=int(v['target_inout']),
                gt_uv_norm=[uv[0] / wh[0], uv[1] / wh[1]] if uv is not None else None,
                refs=[[c2, int(V[c2]['target_inout']), int(V[c2]['head']['input_valid'])] for c2 in cams if c2 != c1],
                gaze_vec=g.tolist(), eye=E.tolist(), target=T.tolist()))
            mid += 1
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / 'protocol_main_views.jsonl', 'w') as f:
        f.writelines(json.dumps(m) + '\n' for m in mains)
    return mains

def load():
    return [json.loads(l) for l in open(OUT / 'protocol_main_views.jsonl')]

def grouped(mains, values, kind='mean'):
    """values: dict main_id -> float. Single-view outputs are identical across a main view's pairs, so
    ref columns keep a main view if any of its pairs falls in the column; each main view weighted once."""
    from sklearn.metrics import average_precision_score
    res = {}
    for c in COLS:
        sel = []
        for m in mains:
            if values.get(m['main_id']) is None: continue
            if c == 'ref_tgt_in' and not any(x[1] == 1 for x in m['refs']): continue
            if c == 'ref_tgt_out' and not any(x[1] == 0 for x in m['refs']): continue
            if c.startswith('psi_'):
                a, b = PSI[COLS.index(c) - 3]
                if not (a <= m['psi'] < b): continue
            sel.append(m)
        if not sel:
            res[c] = dict(value=None, n_main=0); continue
        v = np.array([values[m['main_id']] for m in sel], float)
        if kind == 'ap':
            y = [m['tgt_in'] for m in sel]
            res[c] = dict(value=float(average_precision_score(y, v)) if len(set(y)) > 1 else None, n_main=len(sel))
        else:
            res[c] = dict(value=float(v.mean()), median=float(np.median(v)), n_main=len(sel))
    return res

if __name__ == '__main__':
    import collections
    m = build()
    print(len(m), collections.Counter(int(x['psi'] // 45) for x in m), sum(x['tgt_in'] for x in m))
