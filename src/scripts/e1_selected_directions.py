# 零训练 E1 3D 检查：每折测试场景上，用梯度实验选中的方向（E1_sel）与 A1 方向（E1）做 Pi3X carving 首次命中。3D GT 只用于评价。
# 运行：PYTHONPATH=src envs/selfmvgte/bin/python scripts/e1_selected_directions.py
import json
from pathlib import Path
import numpy as np
from cvgte.firsthit_baseline import march, head_diameter, rows_all
from cvgte.evaluation import valid_point
from cvgte.direction_lookat import unit, angle_deg
R = Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project/outputs'); O = R / 'direction_weight_grid_v1'
rd = lambda p: [json.loads(l) for l in open(p)]
gt3 = {r['sample_id']: r for r in rd(R / 'mvgt_preprocessed_full_v2/evaluation_only.jsonl')}
rows = {r['sample_id']: r for r in rows_all()}
E1 = {x['sample_id']: x for x in rd(R / 'e1_firsthit_v1/predictions_lookat_psi__pi3x__carving.jsonl')}
test = {f: {r['sample_id'] for r in rd(R / f'direction_swap_v1/{f}/manifest.jsonl') if r['split'] == 'test'} for f in ['Commons', 'Kitchen', 'Lab', 'Shop']}
res = {}
for x in rd(O / 'selected_directions.jsonl'):
    if x['sample_id'] not in test[x['fold']]: continue
    T = valid_point(gt3.get(x['sample_id'], {}).get('target_3d', {}))
    if T is None: continue
    row = rows[x['sample_id']]
    with np.load(row['cache_path']) as a:
        K, RT, hw = a['K'].astype(float), a['RT'].astype(float), a['image_hw'][0].astype(int)
        eye = a['eye_xyz_m'].astype(float); lo, hi = map(float, a['distance_interval_m']); depth, valid = a['depth_m'].astype(float), a['depth_valid'].astype(bool)
    start = max(lo, head_diameter(row['views'], RT, eye))
    p, _ = march(eye, unit(np.array(x['direction'])), start, max(hi, start * 1.01), depth, valid, K, RT, hw, 'carving')
    r = res.setdefault(x['fold'], dict(config=x['config'], sel=[], a1=[]))
    r['sel'].append(float(np.linalg.norm(p - T))); r['a1'].append(E1[x['sample_id']]['distance_3d'])
out = {f: dict(config=v['config'], n=len(v['sel']), E1_sel=float(np.mean(v['sel'])), E1_A1=float(np.mean(v['a1'])),
               E1_sel_median=float(np.median(v['sel'])), E1_A1_median=float(np.median(v['a1']))) for f, v in res.items()}
(O / 'e1_selected.json').write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
