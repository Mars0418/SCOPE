# 通用四折单 seed 汇总：某个 A 变体 vs A1（seed42）vs E1，含径向误差分解。
# 运行：PYTHONPATH=src envs/selfmvgte/bin/python src/scripts/summarize_variant.py <输出目录名> <变体名> <标题>
import json, math, sys
from pathlib import Path
import numpy as np
from cvgte.evaluation import metrics_for
R = Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project/outputs'); O = R / sys.argv[1]; NAME = sys.argv[2]; TITLE = sys.argv[3]
FOLDS = ['Commons', 'Kitchen', 'Lab', 'Shop']
rd = lambda p: {json.loads(l)['sample_id']: json.loads(l) for l in open(p)}
ev = rd(R / 'mvgt_preprocessed_full_v2/evaluation_only.jsonl')
E1 = rd(R / 'e1_firsthit_v1/predictions_lookat_psi__pi3x__carving.jsonl')


def decomp(rows):
    A = []
    for x in rows:
        e = ev.get(x['sample_id'], {})
        if not (e.get('target_3d', {}).get('valid') and e.get('eye_3d', {}).get('valid')): continue
        T, G, p = np.array(e['target_3d']['xyz_m']), np.array(e['eye_3d']['xyz_m']), np.array(x['gaze_xyz'])
        vt, vp = T - G, p - G; a = math.acos(np.clip(vt @ vp / np.linalg.norm(vt) / np.linalg.norm(vp), -1, 1))
        A.append((2 * np.linalg.norm(vt) * math.sin(a / 2), abs(np.linalg.norm(vp) - np.linalg.norm(vt))))
    A = np.array(A); return float(A[:, 0].mean()), float(A[:, 1].mean())


K = [('3D', lambda m: m['distance_3d']['mean'], '%.2f'), ('3D中位', lambda m: m['distance_3d']['median'], '%.2f'),
     ('2D', lambda m: m['distance_2d_normalized']['mean'], '%.3f'), ('2D*', lambda m: m['distance_2d_head_visible']['mean'], '%.3f'),
     ('AP', lambda m: m['inout_ap'], '%.3f'), ('角度', lambda m: m['angle_degrees_using_evaluation_gt_eye']['mean'], '%.2f')]
res, lines, out = {}, [f'# {TITLE}：四折 seed 42 汇总', '', '配对对照为同 seed、同划分的 A1（look-at 校正 + ψ 加权）；E1 为沿 A1 方向的零训练首次命中。3D 单位 raw（≈cm）。', ''], {}
for f in FOLDS:
    mp = O / f / 'seed42' / 'evaluation' / 'metrics.json'
    if not mp.exists(): lines.append(f'**{f} 尚未评测**'); continue
    m = json.loads(mp.read_text()); L = rd(O / f / 'seed42' / 'evaluation' / f'predictions_{NAME}.jsonl')
    ref = rd(R / 'direction_swap_4fold_v1' / f / 'seed42' / 'evaluation' / 'predictions_lookat_psi.jsonl')
    e1 = [E1[s] for s in L]
    out[f] = dict(los=m['metrics'][NAME], ref=m['metrics'][next(k for k in m['metrics'] if k != NAME)], e1=metrics_for(e1, 'raw'),
                  paired=m['paired_3d'], epoch=m['checkpoint']['epoch'],
                  decomp=dict(los=decomp(L.values()), ref=decomp(ref.values()), e1=decomp(e1)))
lines += ['| 折 | 方法 | ' + ' | '.join(k for k, _, _ in K) + ' | 仅方向 | \\|Δd\\| |', '|---|---|' + '---:|' * (len(K) + 2)]
for f, d in out.items():
    for name, key in [('A1（对照）', 'ref'), (f'**{NAME}**', 'los'), ('E1', 'e1')]:
        lines.append(f'| {f} | {name} | ' + ' | '.join(fm % g(d[key]) for _, g, fm in K) + ' | %.1f | %.1f |' % d['decomp'][key])
lines += ['', '## 配对 3D 差（变体 − A1）', '']
for f, d in out.items():
    p = d['paired']; lines.append(f"- {f}：均值 {p['mean']:+.2f}，中位 {p['median']:+.2f}，95%CI [{p['bootstrap95'][0]:+.2f}, {p['bootstrap95'][1]:+.2f}]，更好比例 {p['improved_fraction']:.2f}（n={p['n']}，选中 epoch {d['epoch']}）")
if len(out) == 4:
    lines += ['', '## 四折均值（折均）', '', '| 方法 | ' + ' | '.join(k for k, _, _ in K) + ' |', '|---|' + '---:|' * len(K)]
    for name, key in [('A1 seed42', 'ref'), (f'{NAME} seed42', 'los'), ('E1', 'e1')]:
        lines.append(f'| {name} | ' + ' | '.join(fm % np.mean([g(out[f][key]) for f in FOLDS]) for _, g, fm in K) + ' |')
    lines += ['', '参照：A1 五 seed 折均 3D 67.14 ± 0.66；论文 Self-MVGTE 74.09 cm（自监督，监督条件不同）。']
    better = sum(out[f]['paired']['mean'] < 0 for f in FOLDS); gain = np.mean([out[f]['ref']['distance_3d']['mean'] - out[f]['los']['distance_3d']['mean'] for f in FOLDS])
    lines += [f'预注册判定：折均改善 {gain:+.2f}（需 >2），变好折数 {better}/4（需 ≥3） → ' + ('**达到扩展到 5 seed 的门槛**' if gain > 2 and better >= 3 else '**未达门槛**')]
(O / 'summary.md').write_text('\n'.join(lines)); (O / 'summary.json').write_text(json.dumps(out, indent=1, ensure_ascii=False))
print('\n'.join(lines))
