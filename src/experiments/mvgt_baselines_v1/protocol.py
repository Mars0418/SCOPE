"""MVGT paper protocol (Miao et al., ICCV 2025), derived line-by-line from the official code
third_party/mvgt_official_v1/src (commit 3c6615e6):
  data/dataset_multiview.py::Gaze_Dataset_Multiview_CrossScene (test=True, adapt=False)
  eval_multiview_condition.py + utils/evaluation.py::metric_avg_best / ap / euclid_dist.
Pair enumeration: for every frame of every subject of the held-out scene, every camera with an
annotated head is a primary view (one main_id), paired with each of the other cameras (reference).
Groups: reference head annotated {0,1} x reference target visibility raw {0='false',1='true'};
reference visibility 'occlusion'(2) pairs fall in none of the 4 groups (official vis_query in [0,1]).
Dist: primary visibility=='true' (occlusion excluded, computed before occlusion->1 remap), argmax of
64x64 heatmap normalised by heatmap W,H vs GT normalised by image W,H.
AP: primary head valid; GT in-frame = visibility in {true, occlusion}; per-main-view mean score.
Angle: eye & target triangulated, reprojection err <= 35 px; angle(pred, target-eye) (frame-invariant).
Per group: average pair scores within the same main view, then mean over main views.
'overall' (not in the paper table) = all pairs of a main view regardless of reference condition."""
import json, glob, os
from pathlib import Path
import numpy as np

MVGT = Path('/mnt/gpu09/disk1/zhuzhenghan/mvgt')
ROOT = Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project')
OUT = ROOT / 'outputs/mvgt_baselines_v1'
FOLDS = ['Commons', 'Kitchen', 'Lab', 'Shop']
VIS = {'false': 0, 'true': 1, 'occlusion': 2}
REPROJ = 35.0
GROUPS = [(1, 1), (1, 0), (0, 1), (0, 0)]   # (ref head visible, ref target visible)
GROUP_NAMES = {(1, 1): 'head+_tgt+', (1, 0): 'head+_tgt-', (0, 1): 'head-_tgt+', (0, 0): 'head-_tgt-'}


def build_pairs(scene):
    """Exact official ordering (sorted subject folders, annotation order, sorted cams)."""
    pairs, main_id = [], 0
    for folder in sorted(glob.glob(str(MVGT / 'Data' / scene / '*'))):
        subj = os.path.basename(folder)
        annt = json.load(open(MVGT / 'Annotations' / scene / f'{subj}.json'))
        tri = json.load(open(MVGT / 'Annotations' / scene / 'triangulate_3d' / f'{subj}.json'))
        cams = sorted(k for k in annt[0] if k.startswith('Cam'))
        for idx, a in enumerate(annt):
            fn = a['filename']; stem = os.path.splitext(fn)[0]
            assert tri[idx]['filename'] == stem
            t = tri[idx]
            eye_ok = len(t['eye']) > 0 and t['eye_err'] <= REPROJ
            tgt_ok = len(t['target']) > 0 and t['target_err'] <= REPROJ
            vec = (np.array(t['target']) - np.array(t['eye'])).tolist() if (eye_ok and tgt_ok) else None
            for c1 in cams:
                if len(a[c1]['head']) == 0:
                    continue
                for c2 in cams:
                    if c2 == c1:
                        continue
                    pairs.append(dict(scene=scene, subject=subj, filename=fn, sample_id=f'{scene}/{subj}/{stem}',
                        primary=c1, reference=c2, main_id=main_id,
                        vis1=VIS[a[c1]['visibility'].lower()], vis2=VIS[a[c2]['visibility'].lower()],
                        head2=int(len(a[c2]['head']) > 0), gaze_vec_world=vec,
                        eye_world=t['eye'] if eye_ok else None, target_world=t['target'] if tgt_ok else None))
                main_id += 1
    return pairs


def load_pairs(scene):
    p = OUT / 'protocol' / f'pairs_{scene}.jsonl'
    return [json.loads(l) for l in open(p)]


def _avg_by_main(scores, mains):
    """official metric_avg_best (avg part): consecutive runs of the same main_id."""
    out, i = [], 0
    while i < len(scores):
        j = i
        while j < len(scores) and mains[j] == mains[i]:
            j += 1
        out.append((mains[i], float(np.mean(scores[i:j]))))
        i = j
    return out


def grouped(pairs, values, kind):
    """values: per-pair float or None (None = invalid, dropped like the official -1 holder).
    kind: 'dist' / 'angle' -> mean over main views; 'ap' -> values are scores, gt from primary vis."""
    from sklearn.metrics import average_precision_score
    res = {}
    for name, sel in [(GROUP_NAMES[g], g) for g in GROUPS] + [('overall', None)]:
        idx = [k for k, p in enumerate(pairs) if values[k] is not None and
               (sel is None or (p['head2'] == sel[0] and p['vis2'] == sel[1]))]
        if not idx:
            res[name] = dict(value=None, n_main=0); continue
        v = np.array([values[k] for k in idx], float); m = [pairs[k]['main_id'] for k in idx]
        per = _avg_by_main(v, m)
        if kind == 'ap':
            gtm = {}
            for k in idx:
                gtm[pairs[k]['main_id']] = int(pairs[k]['vis1'] != 0)
            y = [gtm[mm] for mm, _ in per]; s = [x for _, x in per]
            val = float(average_precision_score(y, s)) if len(set(y)) > 1 else None
        else:
            val = float(np.mean([x for _, x in per]))
        res[name] = dict(value=val, n_main=len(per), n_pairs=len(idx))
    return res


def angle_deg(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    return float(np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1))))


def angle_values(pairs, pred):
    """pred(pair) -> world direction or None. Official angle validity: gt vector valid & primary head."""
    out = []
    for p in pairs:
        d = pred(p) if p['gaze_vec_world'] is not None else None
        out.append(None if d is None else angle_deg(d, p['gaze_vec_world']))
    return out


def macro(per_fold):
    """4-fold mean of each column (paper: results of the 4 held-out scenes averaged)."""
    cols = list(next(iter(per_fold.values())).keys()); out = {}
    for c in cols:
        xs = [per_fold[f][c]['value'] for f in per_fold]
        out[c] = None if any(x is None for x in xs) else float(np.mean(xs))
    return out


if __name__ == '__main__':
    (OUT / 'protocol').mkdir(parents=True, exist_ok=True); summ = {}
    for s in FOLDS:
        pr = build_pairs(s)
        with open(OUT / 'protocol' / f'pairs_{s}.jsonl', 'w') as f:
            f.writelines(json.dumps(p) + '\n' for p in pr)
        cnt = {GROUP_NAMES[g]: len({p['main_id'] for p in pr if (p['head2'], p['vis2']) == g}) for g in GROUPS}
        summ[s] = dict(pairs=len(pr), main_views=len({p['main_id'] for p in pr}),
                       frames=len({p['sample_id'] for p in pr}),
                       main_views_dist_valid=len({p['main_id'] for p in pr if p['vis1'] == 1}),
                       main_views_angle_valid=len({p['main_id'] for p in pr if p['gaze_vec_world']}),
                       ref_occlusion_pairs=sum(p['vis2'] == 2 for p in pr), main_views_per_group=cnt)
    json.dump(summ, open(OUT / 'protocol' / 'summary.json', 'w'), indent=1)
    print(json.dumps(summ, indent=1))
