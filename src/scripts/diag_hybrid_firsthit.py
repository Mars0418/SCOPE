# 事后诊断（非预注册，不用于选模）：用学习模型预测点给出的方向（Ê→预测点），再沿该方向做 E1 首次命中（Pi3X，carving）。
# 目的：判断学习模型的径向误差能否用"方向取学习、深度取首次命中"来替代。3D GT 只用于评价。
# 运行：PYTHONPATH=src envs/selfmvgte/bin/python src/scripts/diag_hybrid_firsthit.py
import json
from pathlib import Path
import numpy as np
from cvgte.firsthit_baseline import march, head_diameter, rows_all
from cvgte.evaluation import valid_point, metrics_for
from cvgte.direction_lookat import angle_deg, unit
R = Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project/outputs')
rd = lambda p: {json.loads(l)['sample_id']: json.loads(l) for l in open(p)}
gt3 = rd(R / 'mvgt_preprocessed_full_v2/evaluation_only.jsonl'); gt2 = rd(R / 'mvgt_preprocessed_full_v2/labels2d.jsonl')
rows = {r['sample_id']: r for r in rows_all()}
out = {}
for f in ['Commons', 'Kitchen', 'Lab', 'Shop']:
    L = rd(R / f'los_4fold_v1/{f}/seed42/evaluation/predictions_lookat_psi_los.jsonl')
    preds = []
    for sid, x in L.items():
        row = rows[sid]
        with np.load(row['cache_path']) as a:
            K, RT, hw = a['K'].astype(float), a['RT'].astype(float), a['image_hw'][0].astype(int)
            eye = a['eye_xyz_m'].astype(float); lo, hi = map(float, a['distance_interval_m']); depth, valid = a['depth_m'].astype(float), a['depth_valid'].astype(bool)
        start = max(lo, head_diameter(row['views'], RT, eye)); d = unit(np.array(x['gaze_xyz']) - eye)
        xyz, info = march(eye, d, start, max(hi, start * 1.01), depth, valid, K, RT, hw, 'carving')
        lab = gt3.get(sid, {}); T, G = valid_point(lab.get('target_3d', {})), valid_point(lab.get('eye_3d', {}))
        uv = ((K @ (RT[:, :, :3] @ xyz + RT[:, :, 3])[..., None])[..., 0]); z = uv[:, 2]; uvn = uv[:, :2] / z[:, None] / hw[::-1]
        inside = (z > 0) & (uvn >= 0).all(-1) & (uvn <= 1).all(-1)
        views = [dict(distance_2d=float(np.linalg.norm(uvn[i] - np.asarray(gt2[sid]['uv'][i]))) if gt2[sid]['location_valid'][i] else None,
                      inout_valid=bool(gt2[sid]['inout_valid'][i]), inout_gt=gt2[sid]['inout'][i], inout_probability=float(inside[i]),
                      head_visible=row['views'][i]['head_bbox_xyxy'] is not None) for i in range(6)]
        preds.append(dict(sample_id=sid, distance_3d=None if T is None else float(np.linalg.norm(xyz - T)),
                          angle_degrees=None if (T is None or G is None) else angle_deg(xyz - G, T - G), views=views))
    m = metrics_for(preds, 'raw'); ml = metrics_for(list(L.values()), 'raw')
    out[f] = dict(hybrid=m['distance_3d']['mean'], hybrid_median=m['distance_3d']['median'], learned=ml['distance_3d']['mean'], learned_median=ml['distance_3d']['median'])
    print(f, json.dumps(out[f]), flush=True)
print('fold mean: learned %.2f  hybrid %.2f' % (np.mean([v['learned'] for v in out.values()]), np.mean([v['hybrid'] for v in out.values()])))
(R / 'los_4fold_v1/diag_hybrid_firsthit.json').write_text(json.dumps(out, indent=1))
