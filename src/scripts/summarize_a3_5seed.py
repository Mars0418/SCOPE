# A3（A1 + 表面附近密集取点）五 seed 四折汇总：每个 seed 与同 seed 的 A1 配对。
# 运行：PYTHONPATH=src envs/selfmvgte/bin/python src/scripts/summarize_a3_5seed.py
import json
from pathlib import Path
import numpy as np
R = Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project/outputs'); O = R / 'a3_surface_4fold_v1'
FOLDS, SEEDS = ['Commons', 'Kitchen', 'Lab', 'Shop'], [42, 43, 44, 45, 46]
K = [('3D', lambda m: m['distance_3d']['mean'], '%.2f'), ('3D中位', lambda m: m['distance_3d']['median'], '%.2f'), ('2D', lambda m: m['distance_2d_normalized']['mean'], '%.3f'),
     ('2D*', lambda m: m['distance_2d_head_visible']['mean'], '%.3f'), ('AP', lambda m: m['inout_ap'], '%.3f'), ('角度', lambda m: m['angle_degrees_using_evaluation_gt_eye']['mean'], '%.2f')]
M = {}; missing = []
for f in FOLDS:
    for s in SEEDS:
        p = O / f / f'seed{s}' / 'evaluation' / 'metrics.json'
        if not p.exists(): missing.append((f, s)); continue
        m = json.loads(p.read_text()); M[(f, s)] = dict(A3=m['metrics']['A3_surface'], A1=m['metrics'][f'A1_seed{s}'], paired=m['paired_3d'], epoch=m['checkpoint']['epoch'])
ms = lambda v, fm: (fm % np.mean(v)) + (f' ± {fm % np.std(v, ddof=1)}' if len(v) > 1 else '')
lines = ['# A3（A1 + 表面附近密集取点）四折 × 5 seed 汇总', '', '每个 seed 都与同 seed 的 A1（look-at 校正 + ψ 加权）配对；表中为跨 seed 均值 ± 标准差，"折均"先在每个 seed 内取 4 折平均。3D 单位 raw（≈cm）。', '']
if missing: lines += [f'**缺失**：{missing}', '']
seeds_full = [s for s in SEEDS if all((f, s) in M for f in FOLDS)]
lines += ['| 方法 | ' + ' | '.join(FOLDS) + ' | 折均 3D | 折均 2D | 折均 2D* | 折均 AP | 折均角度 |', '|---|' + '---:|' * 9]
for v in ['A1', 'A3']:
    cells = [ms([M[(f, s)][v]['distance_3d']['mean'] for s in SEEDS if (f, s) in M], '%.2f') for f in FOLDS]
    fold_means = {k: [np.mean([g(M[(f, s)][v]) for f in FOLDS]) for s in seeds_full] for k, g, _ in K}
    lines.append(f'| {"A1（look-at+ψ）" if v == "A1" else "**A3（+表面附近取点）**"} | ' + ' | '.join(cells) + ' | ' +
                 ' | '.join(ms(fold_means[k], fm) for k, _, fm in K if k != '3D中位') + ' |')
lines += ['', '## 配对 3D 差（A3 − A1）', '', '| 折 | ' + ' | '.join(f'seed {s}' for s in SEEDS) + ' | 均值 ± 标准差 | CI 不含 0 的 seed 数 |', '|---|' + '---:|' * 7]
for f in FOLDS:
    d = [M[(f, s)]['paired'] for s in SEEDS if (f, s) in M]
    lines.append(f'| {f} | ' + ' | '.join(f"{M[(f, s)]['paired']['mean']:+.2f}" if (f, s) in M else '–' for s in SEEDS) +
                 f" | {np.mean([x['mean'] for x in d]):+.2f} ± {np.std([x['mean'] for x in d], ddof=1):.2f} | {sum(x['bootstrap95'][1] < 0 for x in d)}/{len(d)} |")
lines += ['', f'选中 epoch（A3）：' + '；'.join(f"{f} " + ','.join(str(M[(f, s)]['epoch']) for s in SEEDS if (f, s) in M) for f in FOLDS)]
(O / 'summary_5seed.md').write_text('\n'.join(lines)); print('\n'.join(lines))
