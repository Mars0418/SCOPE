# 只读诊断：look-at 参考射线取“去畸变头框中心”还是“输入眼点 Ê 的投影方向”（后者对应 Gaze360 官方的 mid-eye 定义）。
# 3D GT 只用于评价。运行：PYTHONPATH=src envs/selfmvgte/bin/python src/scripts/diag_lookat_reference_ray.py
import json, glob, numpy as np
from cvgte.direction_lookat import lookat_rotation, crop_centre_ray, GAT_BASIS, unit, angle_deg
R0 = '/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project/outputs'
ev = {json.loads(l)['sample_id']: json.loads(l) for l in open(R0 + '/mvgt_preprocessed_full_v2/evaluation_only.jsonl')}
fv = {}
for f in glob.glob('/mnt/gpu09/disk1/zhuzhenghan/mvgt/Annotations/*/*.json'):
    sc, s = f.split('/')[-2], f.split('/')[-1][:-5]
    for a in json.load(open(f)):
        fv[f'{sc}/{s}/{a["filename"].split(".")[0]}'] = [(a.get(f'Cam{c}') or {}).get('Face_vis') for c in range(1, 7)]
rows = []
for sc in ['Commons', 'Kitchen', 'Lab', 'Shop']:
    for l in open(f'{R0}/surface_sampling_gt_pi3x/full/shards/{sc}/manifest.jsonl'):
        r = json.loads(l); e = ev.get(r['sample_id'], {})
        T = e.get('target_3d', {}); E = e.get('eye_3d', {})
        if not (T.get('valid') and E.get('valid')): continue
        u = unit(np.array(T['xyz_m']) - np.array(E['xyz_m']))
        with np.load(r['feature_cache_path']) as f:
            gat, head, eye, RT = f['camera_directions_gat'], f['head_available'], f['eye_xyz_m'].astype(float), f['RT'].astype(float)
        for j, i in enumerate(np.flatnonzero(head)):
            R, t = RT[i, :, :3], RT[i, :, 3]; g = GAT_BASIS @ unit(gat[j])
            ray_box = crop_centre_ray(r['views'][i]); ray_eye = unit(R @ eye + t)
            rows.append(dict(scene=sc, face=fv.get(r['sample_id'], [None] * 6)[i], off=angle_deg(ray_box, [0, 0, 1]),
                             sep=angle_deg(ray_box, ray_eye), raw=angle_deg(R.T @ g, u),
                             box=angle_deg(R.T @ lookat_rotation(ray_box) @ g, u), eye=angle_deg(R.T @ lookat_rotation(ray_eye) @ g, u)))
print('views', len(rows), 'median angle between box-centre ray and eye ray %.2f deg, p95 %.2f' % (np.median([x['sep'] for x in rows]), np.percentile([x['sep'] for x in rows], 95)))
for sc in ['Commons', 'Lab', 'Shop', 'Kitchen']:
    s = [x for x in rows if x['scene'] == sc and x['face'] == 1]
    print(f'{sc:8s} frontal n={len(s):4d} median err raw {np.median([x["raw"] for x in s]):.1f} box {np.median([x["box"] for x in s]):.1f} eye {np.median([x["eye"] for x in s]):.1f}')
for lo, hi in [(0, 10), (10, 20), (20, 30), (30, 50)]:
    s = [x for x in rows if x['face'] == 1 and lo <= x['off'] < hi]
    print(f' frontal off-axis {lo}-{hi}: n={len(s)} raw {np.median([x["raw"] for x in s]):.1f} box {np.median([x["box"] for x in s]):.1f} eye {np.median([x["eye"] for x in s]):.1f}')
