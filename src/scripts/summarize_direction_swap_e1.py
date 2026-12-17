# 汇总：A0 协议方向替换（Kitchen/Shop 两折）+ E1 零训练首次命中基线，同一测试样本配对。
# 运行：PYTHONPATH=src envs/selfmvgte/bin/python src/scripts/summarize_direction_swap_e1.py
import json
from pathlib import Path
import numpy as np
from cvgte.evaluation import metrics_for
O = Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project/outputs')
rd = lambda p: [json.loads(l) for l in open(p)]
E1 = {'E1 original/pi3x/carving': O / 'e1_firsthit_v1/predictions_original__pi3x__carving.jsonl',
      'E1 lookat_psi/pi3x/carving（预注册主配置）': O / 'e1_firsthit_v1/predictions_lookat_psi__pi3x__carving.jsonl',
      'E1 lookat_psi/mapanything/carving': O / 'e1_firsthit_v1/predictions_lookat_psi__mapanything__carving.jsonl',
      'E1 lookat_psi/pi3x/carving_surface（事后变体）': O / 'e1_firsthit_v1_posthoc_surface/predictions_lookat_psi__pi3x__carving_surface.jsonl',
      'E1 oracle GT 方向/pi3x/carving（诊断）': O / 'e1_firsthit_v1/predictions_oracle_gt_direction__pi3x__carving.jsonl'}


def paired(a, b):
    d = np.array([b[s]['distance_3d'] - a[s]['distance_3d'] for s in a if s in b and a[s]['distance_3d'] is not None and b[s]['distance_3d'] is not None])
    rng = np.random.default_rng(42); bs = [rng.choice(d, len(d)).mean() for _ in range(2000)]
    return dict(n=len(d), mean=float(d.mean()), median=float(np.median(d)), ci95=np.percentile(bs, [2.5, 97.5]).tolist(), better=float((d < 0).mean()))


out, lines = {}, ['# 方向替换（A0 协议）与 E1 零训练基线：汇总', '', '3D 为 raw_calibration_unit；角度用评价 GT 眼点；单 seed、单折；配对 bootstrap 按帧重采样，帧间相关，仅探索性。', '']
for fold in ['Kitchen', 'Shop']:
    test = [r['sample_id'] for r in rd(O / f'direction_swap_v1/{fold}/manifest.jsonl') if r['split'] == 'test']
    models = {}
    if fold == 'Kitchen': models['A0 原始权重（历史）'] = O / 'surface_sampling_gt_pi3x/full/evaluation/predictions_uniform.jsonl'
    models['学习 baseline（本轮重训）'] = O / f'direction_swap_v1/{fold}/evaluation/predictions_baseline.jsonl'
    models['学习 lookat_psi（只换方向）'] = O / f'direction_swap_v1/{fold}/evaluation/predictions_lookat_psi.jsonl'
    models.update(E1)
    preds = {}
    for k, p in models.items():
        if not Path(p).exists(): continue
        byid = {x['sample_id']: x for x in rd(p)}
        preds[k] = {s: byid[s] for s in test if s in byid}
        if len(preds[k]) != len(test) and 'oracle' not in k: raise RuntimeError(f'{k} missing test samples')
    lines += [f'## {fold} 测试（{len(test)} 时刻）', '', '| 方法 | 3D 均值↓ | 3D 中位↓ | 2D 均值↓ | 2D 中位↓ | 角度↓ | in/out AP↑ |', '|---|---:|---:|---:|---:|---:|---:|']
    out[fold] = {}
    for k, v in preds.items():
        m = metrics_for(list(v.values()), 'raw_calibration_unit'); out[fold][k] = m
        lines.append(f"| {k} | {m['distance_3d']['mean']:.2f} | {m['distance_3d']['median']:.2f} | {m['distance_2d_normalized']['mean']:.4f} | {m['distance_2d_normalized']['median']:.4f} | {m['angle_degrees_using_evaluation_gt_eye']['mean']:.2f} | {m['inout_ap']:.4f} |")
    n3 = out[fold][next(iter(out[fold]))]['distance_3d']['n']
    lines += ['', f'3D 有效 {n3} 时刻。', '', '配对 3D 差（后者 − 学习 baseline）：', '']
    base = '学习 baseline（本轮重训）'
    if base in preds:
        for k in preds:
            if k == base: continue
            p = paired(preds[base], preds[k]); out[fold]['paired:' + k] = p
            lines.append(f"- {k}：均值 {p['mean']:+.2f}，中位 {p['median']:+.2f}，95%CI [{p['ci95'][0]:+.2f}, {p['ci95'][1]:+.2f}]，更好比例 {p['better']:.2f}（n={p['n']}）")
    lines.append('')
(O / 'direction_swap_v1/summary.json').write_text(json.dumps(out, indent=1, ensure_ascii=False))
(O / 'direction_swap_v1/summary.md').write_text('\n'.join(lines))
print('\n'.join(lines))
