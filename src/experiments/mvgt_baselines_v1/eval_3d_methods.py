"""MVGT official-protocol 2D Dist (and AP when per-view in/out scores were saved) for existing 3D methods,
CPU only, from saved test predictions (no retraining, no re-inference).
Dist: predicted 3D point (raw calibration unit = cm) projected into the PRIMARY view with the released
calibration (K, R, T, dist; cv2.projectPoints, original distorted image plane), normalised by image W,H and
clipped to [0,1] (a heatmap argmax is always inside the image); compared with the released 2D GT; only pairs
whose primary target visibility == 'true' (official). AP: per-pair score = the method's in/out probability for
the primary view; GT = visibility in {true, occlusion}. Frames without a prediction are dropped (coverage listed)."""
import json, os, sys
from pathlib import Path
import numpy as np, cv2
from protocol import MVGT, OUT, ROOT, FOLDS, load_pairs, grouped, macro

def rc(intri, extri):
    fi, fe = cv2.FileStorage(intri, cv2.FILE_STORAGE_READ), cv2.FileStorage(extri, cv2.FILE_STORAGE_READ)
    nn = fe.getNode('names'); names = [nn.at(i).string() for i in range(nn.size())]
    return {c: dict(K=fi.getNode(f'K_{c}').mat(), dist=fi.getNode(f'dist_{c}').mat(), R=cv2.Rodrigues(fe.getNode(f'R_{c}').mat())[0],
                    T=fe.getNode(f'T_{c}').mat()) for c in names}

_C = {}
def calib(scene, subj, filename):
    folder = MVGT / 'Data' / scene / subj
    if (folder / 'Calibration/extri.yml').exists(): key = (scene, subj, 'Calibration')
    else:
        fr = int(os.path.splitext(filename)[0])
        key = next((scene, subj, c) for c in sorted(p.name for p in folder.iterdir() if p.name.startswith('Calib')) if fr <= int(c.split('_')[1].split('to')[1]))
    if key not in _C: d = folder / key[2]; _C[key] = rc(str(d / 'intri.yml'), str(d / 'extri.yml'))
    return _C[key]

_A = {}
def ann2d(scene, subj, filename, cam):
    if (scene, subj) not in _A: _A[(scene, subj)] = {a['filename']: a for a in json.load(open(MVGT / 'Annotations' / scene / f'{subj}.json'))}
    return _A[(scene, subj)][filename][cam]

def c0500(path_tmpl):
    def f(fold):
        out = {}
        p = Path(path_tmpl.format(fold=fold))
        for l in open(p):
            r = json.loads(l)
            if r.get('status') == 'predicted': out[r['sample_id']] = (np.array(r['gaze_xyz_cm'], float), None)
        return out
    return f

def selfmvgte(dir_tmpl):
    def f(fold):
        d = Path(dir_tmpl.format(fold=fold)); pr = json.load(open(d / 'predictions.json'))
        man = {json.loads(l)['sample_id']: json.loads(l) for l in open(ROOT / f'outputs/selfmvgte_reproduce_v1/loso/{fold}/manifest.jsonl')}
        return {sid: (np.array(v['gaze_xyz_m'], float) * 100., {vv['camera']: v['inout_probability'][i] for i, vv in enumerate(man[sid]['views'])}) for sid, v in pr.items()}
    return f

C5R = str(ROOT / 'outputs/c0500_ray_v1/runs/MVGT/{fold}/%s/seed%d/evaluation_best_loss/predictions_global_mean.jsonl')
METHODS = {f'{m}_s{s}': c0500(C5R % (m, s)) for m in ['R7', 'C5', 'C0500'] for s in (42, 43)}
METHODS.update({f'{m}_s42': c0500(C5R % (m, 42)) for m in ['R6', 'R4']})
METHODS.update({f'B0_s{s}': c0500(str(ROOT / f'outputs/c0400_ablation_v1/runs/MVGT/{{fold}}/B0/seed{s}/evaluation_best_loss/predictions_global_mean.jsonl')) for s in (42, 43)})
METHODS['SelfMVGTE_UNI22_GT3D_s42'] = selfmvgte(str(ROOT / 'experiments/unified_2x2/runs/loso_gt3d/{fold}/seed42'))
METHODS['SelfMVGTE_SR0_pseudo_s42'] = selfmvgte(str(ROOT / 'outputs/selfmvgte_reproduce_v1/original_teacher_loso_v1/{fold}/seed42'))
METHODS['SelfMVGTE_cleanGT_s42'] = selfmvgte(str(ROOT / 'outputs/selfmvgte_cleangt_v1/runs/{fold}/seed42'))

def run(name, loader):
    per, cov, chk = {}, {}, []
    for fold in FOLDS:
        pred = loader(fold); pairs = load_pairs(fold)
        proj = {}
        for p in pairs:
            k = (p['sample_id'], p['primary'])
            if k in proj or p['sample_id'] not in pred: continue
            X = pred[p['sample_id']][0]
            if p['target_world'] is not None and len(chk) < 400: chk.append(float(np.linalg.norm(X - np.array(p['target_world']))))
            c = calib(p['scene'], p['subject'], p['filename'])[p['primary']]
            uv, _ = cv2.projectPoints(X.reshape(1, 1, 3), cv2.Rodrigues(c['R'])[0], c['T'], c['K'], c['dist'])
            z = (c['R'] @ X + c['T'].ravel())[2]
            a = ann2d(p['scene'], p['subject'], p['filename'], p['primary'])
            W, H = 4000., 3000.
            if z <= 0: n = None
            else: n = np.clip(uv.ravel() / [W, H], 0, 1)
            proj[k] = (n, a)
        dist, apv = [], []
        for p in pairs:
            k = (p['sample_id'], p['primary']); v = proj.get(k)
            if v is None: dist.append(None); apv.append(None); continue
            n, a = v
            if p['vis1'] == 1 and n is not None and len(a['coordinate']) == 2:
                dist.append(float(np.linalg.norm(n - np.array(a['coordinate']) / [4000., 3000.])))
            else: dist.append(None)
            io = pred[p['sample_id']][1]; apv.append(None if io is None else float(io[p['primary']]))
        per[fold] = dict(dist=grouped(pairs, dist, 'dist'))
        if any(x is not None for x in apv): per[fold]['ap'] = grouped(pairs, apv, 'ap')
        cov[fold] = dict(frames=len({p['sample_id'] for p in pairs}), frames_with_pred=len({p['sample_id'] for p in pairs if p['sample_id'] in pred}))
    res = dict(per_fold=per, coverage=cov, macro={k: macro({f: per[f][k] for f in FOLDS}) for k in per[FOLDS[0]]},
               check_3d_dist_vs_triangulated_target_cm_median=float(np.median(chk)) if chk else None)
    return res

if __name__ == '__main__':
    names = sys.argv[1:] or list(METHODS)
    (OUT / 'ours_3d').mkdir(parents=True, exist_ok=True); allr = {}
    p = OUT / 'ours_3d' / 'dist_ap.json'
    if p.exists(): allr = json.load(open(p))
    for n in names:
        try: allr[n] = run(n, METHODS[n])
        except FileNotFoundError as e: print(n, 'missing', e); continue
        m = allr[n]['macro']; print(n, {k: {c: (round(v, 4) if v is not None else None) for c, v in r.items()} for k, r in m.items()}, allr[n]['check_3d_dist_vs_triangulated_target_cm_median'], allr[n]['coverage'])
    json.dump(allr, open(p, 'w'), indent=1)
