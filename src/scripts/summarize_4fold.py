# 四折 × seed 汇总：baseline vs lookat_psi（A0 协议）+ E1 零训练；与论文 Self-MVGTE 并列（不可直接排名）。
# 运行：PYTHONPATH=src envs/selfmvgte/bin/python src/scripts/summarize_4fold.py
import json
from pathlib import Path
import numpy as np
from cvgte.evaluation import metrics_for
R = Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project/outputs')
O4, DS = R / 'direction_swap_4fold_v1', R / 'direction_swap_v1'
FOLDS, SEEDS, VARIANTS = ['Commons', 'Kitchen', 'Lab', 'Shop'], [42, 43, 44, 45, 46], ['baseline', 'lookat_psi']
rd = lambda p: [json.loads(l) for l in open(p)]
KEYS = [('3D', lambda m: m['distance_3d']['mean']), ('3D中位', lambda m: m['distance_3d']['median']),
        ('2D', lambda m: m['distance_2d_normalized']['mean']), ('2D*', lambda m: m['distance_2d_head_visible']['mean']),
        ('AP', lambda m: m['inout_ap']), ('角度', lambda m: m['angle_degrees_using_evaluation_gt_eye']['mean'])]
PAPER = {'3D': 74.09, '2D': 0.108, '2D*': 0.093, 'AP': 0.910, '角度': 13.08}
fmt = lambda k, x: ('%.2f' if k in ('3D', '3D中位', '角度') else '%.3f') % x

tests = {f: [r['sample_id'] for r in rd(DS / f / 'manifest.jsonl') if r['split'] == 'test'] for f in FOLDS}
res = {}  # res[name][seed][fold] = metrics ; name in variants + E1 configs (seed None)
pooled = {}
missing = []
for s in SEEDS:
    for f in FOLDS:
        p = O4 / f / f'seed{s}' / 'evaluation'
        for v in VARIANTS:
            q = p / f'predictions_{v}.jsonl'
            if not q.exists(): missing.append((f, s, v)); continue
            P = rd(q); res.setdefault(v, {}).setdefault(s, {})[f] = metrics_for(P, 'raw_calibration_unit')
            pooled.setdefault((v, s), []).extend(P)
E1 = {'E1 lookat_psi/pi3x/carving': R / 'e1_firsthit_v1/predictions_lookat_psi__pi3x__carving.jsonl',
      'E1 original/pi3x/carving': R / 'e1_firsthit_v1/predictions_original__pi3x__carving.jsonl'}
for name, path in E1.items():
    by = {x['sample_id']: x for x in rd(path)}
    for f in FOLDS:
        P = [by[i] for i in tests[f]]
        res.setdefault(name, {}).setdefault(0, {})[f] = metrics_for(P, 'raw_calibration_unit'); pooled.setdefault((name, 0), []).extend(P)

lines = ['# 方向替换四折 × 5 seed 汇总', '', '3D 单位 raw（≈cm，未用标定板确认）；角度用评价 GT 眼点；"折均"=4 个折均值的平均（主口径），"合并"=全部测试样本加权（次口径）。seed 间给出 均值 ± 标准差。', '']
if missing: lines += [f'**尚缺评测**：{missing}', '']
lines += ['## 逐折（跨 seed 均值 ± 标准差）', '']
for k, g in KEYS:
    lines += [f'### {k}', '', '| 方法 | ' + ' | '.join(FOLDS) + ' | 折均 | 合并 |', '|---|' + '---:|' * 6]
    for name, bys in res.items():
        cells = []
        for f in FOLDS:
            vals = [g(bys[s][f]) for s in bys if f in bys[s] and g(bys[s][f]) is not None]
            cells.append((fmt(k, np.mean(vals)) + (f' ± {fmt(k, np.std(vals, ddof=1))}' if len(vals) > 1 else '')) if vals else '–')
        fm = [np.mean([g(bys[s][f]) for f in FOLDS]) for s in bys if all(f in bys[s] for f in FOLDS)]
        pm = [g(metrics_for(pooled[(name, s)], 'raw')) for s in bys if all(f in bys[s] for f in FOLDS)]
        c = lambda v: (fmt(k, np.mean(v)) + (f' ± {fmt(k, np.std(v, ddof=1))}' if len(v) > 1 else '')) if v else '–'
        lines.append(f'| {name} | ' + ' | '.join(cells) + f' | {c(fm)} | {c(pm)} |')
    lines.append('')
lines += ['## 配对 3D 差（lookat_psi − baseline，每折每 seed）', '', '| 折 | seed | n | 均值 | 95%CI（帧级 bootstrap） | 更好比例 |', '|---|---:|---:|---:|---|---:|']
diffs = {}
for f in FOLDS:
    for s in SEEDS:
        p = O4 / f / f'seed{s}' / 'evaluation' / 'metrics.json'
        if not p.exists(): continue
        d = json.loads(p.read_text())['paired_3d']; diffs.setdefault(f, []).append(d['mean'])
        lines.append(f"| {f} | {s} | {d['n']} | {d['mean']:+.2f} | [{d['bootstrap95'][0]:+.2f}, {d['bootstrap95'][1]:+.2f}] | {d['improved_fraction']:.2f} |")
lines += ['', '跨 seed 的配对差均值 ± 标准差：' + '；'.join(f'{f} {np.mean(v):+.2f} ± {np.std(v, ddof=1) if len(v) > 1 else float("nan"):.2f}' for f, v in diffs.items()), '']
flag = [f for f, v in diffs.items() if len(v) > 1 and abs(np.mean(v)) < 2 * np.std(v, ddof=1)]
lines += [f'效应绝对值小于 2 倍 seed 标准差的折（原追加规则已因修订 1 失效，仅作提示）：{flag or "无"}', '']
lines += ['## 与论文 Self-MVGTE（四折，自监督）并列——监督条件不同，不可直接排名', '', '| 方法 | 监督 | 3D | 2D | 2D* | AP | 角度 |', '|---|---|---:|---:|---:|---:|---:|',
          f"| 论文 Self-MVGTE | 伪标签 | {PAPER['3D']} cm | {PAPER['2D']} | {PAPER['2D*']} | {PAPER['AP']} | {PAPER['角度']}° |"]
for name, bys in res.items():
    sup = '无（零训练）' if name.startswith('E1') else '跨场景 GT 2D'
    row = []
    for k in ['3D', '2D', '2D*', 'AP', '角度']:
        g = dict(KEYS)[k]; fm = [np.mean([g(bys[s][f]) for f in FOLDS]) for s in bys if all(f in bys[s] for f in FOLDS)]
        row.append((fmt(k, np.mean(fm)) + (f' ± {fmt(k, np.std(fm, ddof=1))}' if len(fm) > 1 else '')) if fm else '–')
    lines.append(f'| {name}（折均） | {sup} | ' + ' | '.join(row) + ' |')
lines.append('')
(O4 / 'summary.md').write_text('\n'.join(lines)); (O4 / 'summary.json').write_text(json.dumps(dict(results=res, paired=diffs, missing=missing), indent=1, ensure_ascii=False, default=str))
print('\n'.join(lines))
