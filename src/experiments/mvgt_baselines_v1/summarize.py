"""Collect all baselines into outputs/mvgt_baselines_v1/RESULTS.md (4-fold macro mean, paper column order)."""
import json
from protocol import OUT, FOLDS
C = ['head+_tgt+', 'head+_tgt-', 'head-_tgt+', 'head-_tgt-', 'overall']
H = '| 方法 | 头+目标+ | 头+目标− | 头−目标+ | 头−目标− | overall |\n|---|---:|---:|---:|---:|---:|'
PAPER = {'Dist': [0.129, 0.122, 0.161, 0.152], 'AP': [0.909, 0.912, 0.836, 0.868]}
f = lambda x, d=2: '—' if x is None else f'{x:.{d}f}'
L = ['# MVGT 基线（MVGT 论文协议，四折留一场景，四折等权平均）', '',
     '列 = 参考视角 头可见/不可见 × 目标可见/不可见；overall 不分组（论文表无此列）。参考视角目标为 occlusion 的对不进任何四列（官方代码）。', '']
mv = {s: json.load(open(OUT / 'mvgt_official' / s / 'result.json')) for s in FOLDS if (OUT / 'mvgt_official' / s / 'result.json').exists()}
if len(mv) == 4:
    L += ['## 2D Dist / AP（MVGT 官方发布权重 multiview_ckpts）', '', H]
    for key, name, d in [('dist', 'Dist↓', 3), ('ap', 'AP↑', 3)]:
        vals = [sum(mv[s]['shared'][key][c]['value'] for s in FOLDS) / 4 for c in C]
        L.append(f'| MVGT 官方权重 {name} | ' + ' | '.join(f(v, d) for v in vals) + ' |')
        L.append(f'| 论文 Table1 Ours {name} | ' + ' | '.join(f(v, 3) for v in PAPER['Dist' if key == 'dist' else 'AP']) + ' | — |')
    L += ['', '官方聚合与共享评估器逐项一致（见各折 result.json official/shared）。', '']
ang = []
g = json.load(open(OUT / 'gat' / 'angles.json'))['macro']
for k, n in [('GaT_primary', 'GaT 主视角'), ('GaT_min_over_views', 'GaT 逐帧多视角最小（oracle）'), ('GaT+W1', 'GaT+W1 融合'),
             ('MVDir_seed42', 'MVDir geo seed42'), ('MVDir_seed43', 'MVDir geo seed43')]:
    ang.append((n, g[k]))
if (OUT / 'unigaze' / 'angles.json').exists():
    u = json.load(open(OUT / 'unigaze' / 'angles.json'))['macro']
    ang += [('UniGaze-H 主视角（仅有预测视角）', u['unigaze_primary']), ('UniGaze-H 逐帧多视角最小', u['unigaze_min_over_views']),
            ('GaT 主视角（同 UniGaze 子集）', u['GaT_primary_common'])]
if len(mv) == 4:
    ang.append(('MVGT 官方权重 3D 方向头（主视角）', {c: sum(mv[s]['shared']['angle'][c]['value'] for s in FOLDS) / 4 for c in C}))
L += ['## 3D 视线方向角度误差（°，参考眼点=官方三角化眼点，重投影≤35px）', '', H]
L += [f'| {n} | ' + ' | '.join(f(r[c]) for c in C) + ' |' for n, r in ang]
(OUT / 'RESULTS.md').write_text('\n'.join(L) + '\n'); print('\n'.join(L))
