# 方向加权梯度实验 + GaT 置信度代理消融（零训练）。
# 选参准则只用训练场景的 2D 投影角误差：在有 GT 2D 的视角里，比较"输入眼点 Ê 沿融合方向的投影方向"与"Ê 投影点→GT 2D 点"的图像平面夹角
# （与已锁定的"κ 只用 2D 投影角度损失"一致）。3D 角度（GT 眼点→GT 目标）只用于报告，不参与选择。
# 运行：PYTHONPATH=src envs/selfmvgte/bin/python src/scripts/direction_weight_grid.py
import json, itertools
from pathlib import Path
import numpy as np
from cvgte.direction_lookat import lookat_rotation, crop_centre_ray, GAT_BASIS, unit
R = Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project/outputs'); O = R / 'direction_weight_grid_v1'
SCENES = ['Commons', 'Kitchen', 'Lab', 'Shop']
rd = lambda p: [json.loads(l) for l in open(p)]
gt2 = {r['sample_id']: r for r in rd(R / 'mvgt_preprocessed_full_v2/labels2d.jsonl')}
gt3 = {r['sample_id']: r for r in rd(R / 'mvgt_preprocessed_full_v2/evaluation_only.jsonl')}
raw = {}
for s in SCENES:
    p = O / 'gat_raw' / f'{s}.jsonl'
    if p.exists(): raw.update({x['sample_id']: x for x in rd(p)})

# ---- per-sample view data (input-only) ----
samples = []
for s in SCENES:
    for r in rd(R / f'surface_sampling_gt_pi3x/full/shards/{s}/manifest.jsonl'):
        with np.load(r['feature_cache_path']) as f:
            gat, head, eye = f['camera_directions_gat'], f['head_available'], f['eye_xyz_m'].astype(float)
        with np.load(r['cache_path']) as a:
            K, RT, scale = a['K'].astype(float), a['RT'].astype(float), float(a['scene_scale_m'])
        ids = np.flatnonzero(head); G, psi, nrm, flip = [], [], [], []
        rr = raw.get(r['sample_id'])
        for j, i in enumerate(ids):
            Rm, t = RT[i, :, :3], RT[i, :, 3]
            g = Rm.T @ (lookat_rotation(crop_centre_ray(r['views'][i])) @ (GAT_BASIS @ unit(gat[j])))
            C = -Rm.T @ t; psi.append(np.degrees(np.arccos(np.clip(unit(g) @ unit(C - eye), -1, 1)))); G.append(g)
            if rr is not None:
                gr, gf = np.array(rr['raw'][j]), np.array(rr['flip'][j])
                nrm.append(np.linalg.norm(gr)); flip.append(np.degrees(np.arccos(np.clip(unit(gr) @ unit(gf * [-1, 1, 1]), -1, 1))))
        lab3 = gt3.get(r['sample_id'], {}); T, E = lab3.get('target_3d', {}), lab3.get('eye_3d', {})
        u3 = unit(np.array(T['xyz_m']) - np.array(E['xyz_m'])) if T.get('valid') and E.get('valid') else None
        samples.append(dict(sid=r['sample_id'], scene=s, eye=eye, K=K, RT=RT, scale=scale, G=np.array(G), psi=np.array(psi),
                            nrm=np.array(nrm) if nrm else None, flip=np.array(flip) if flip else None, u3=u3, lab=gt2[r['sample_id']]))


def proj(p, K, RT):
    c = RT[:, :, :3] @ p + RT[:, :, 3]; h = (K @ c[..., None])[..., 0]
    return h[:, :2] / h[:, 2:3], c[:, 2]


def angle2d(s, d):
    """Mean image-plane angle over views with GT 2D (448-canonical, undistorted)."""
    pe, ze = proj(s['eye'], s['K'], s['RT']); pd, zd = proj(s['eye'] + .05 * s['scale'] * d, s['K'], s['RT'])
    out = []
    for i in range(6):
        if not s['lab']['location_valid'][i] or ze[i] <= 0 or zd[i] <= 0: continue
        a, b = pd[i] - pe[i], np.asarray(s['lab']['uv'][i]) * 448 - pe[i]
        if np.linalg.norm(a) < 1 or np.linalg.norm(b) < 5: continue
        out.append(np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1))))
    return out


def weights(s, cfg):
    kind = cfg[0]; psi = s['psi']; c = np.clip(np.cos(np.radians(psi)), 0, None)
    if kind == 'equal': return np.ones(len(psi))
    if kind == 'psi': _, p, f = cfg; return c ** p + f
    if kind == 'psi_hard': return (psi < cfg[1]).astype(float) if (psi < cfg[1]).any() else np.ones(len(psi))
    if s['nrm'] is None: return None
    if kind == 'norm': return s['nrm'] ** cfg[1]
    if kind == 'flip': return np.exp(-s['flip'] / cfg[1])
    if kind == 'psi_flip': return (c + .15) * np.exp(-s['flip'] / cfg[1])
    if kind == 'psi_norm': _, p, f, q = cfg; return (c ** p + f) * s['nrm'] ** q
    raise ValueError(cfg)


CFGS = [('equal',)] + [('psi', p, f) for p, f in itertools.product([.5, 1, 2, 4, 6, 8, 16], [0, .02, .05, .15, .3, .6, 1.0])] + \
       [('psi_hard', t) for t in (60, 75, 90, 120)] + [('norm', q) for q in (1, 2, 4, 8)] + [('flip', sc) for sc in (5, 10, 20, 40)] + \
       [('psi_flip', sc) for sc in (10, 20)] + [('psi_norm', p, f, q) for p, f, q in itertools.product([1, 2, 4, 8], [.05, .15, .3, .6, 1.0, 2.0], [1, 2, 4, 8])]
name = lambda c: '_'.join(str(x) for x in c)
table = {}
for cfg in CFGS:
    per = {sc: dict(a2=[], a3=[]) for sc in SCENES}; ok = True
    for s in samples:
        w = weights(s, cfg)
        if w is None: ok = False; break
        d = unit((w[:, None] * unit(s['G'])).sum(0)) if w.sum() > 0 else unit(unit(s['G']).mean(0))
        per[s['scene']]['a2'] += angle2d(s, d)
        if s['u3'] is not None: per[s['scene']]['a3'].append(np.degrees(np.arccos(np.clip(d @ s['u3'], -1, 1))))
    if ok:
        table[name(cfg)] = {sc: dict(angle2d=float(np.mean(v['a2'])), angle3d=float(np.mean(v['a3'])), n2d=len(v['a2']), n3d=len(v['a3'])) for sc, v in per.items()}
A1 = 'psi_1_0.15'
sel = {}
for fold in SCENES:
    train = [s for s in SCENES if s != fold]
    def crit(k):  # view-weighted mean 2D angle over the three training scenes
        return sum(table[k][s]['angle2d'] * table[k][s]['n2d'] for s in train) / sum(table[k][s]['n2d'] for s in train)
    best = min(table, key=crit)
    sel[fold] = dict(selected=best, train_angle2d=crit(best), A1_train_angle2d=crit(A1), equal_train_angle2d=crit('equal'),
                     test=dict(selected=table[best][fold], A1=table[A1][fold], equal=table['equal'][fold]))
lines = ['# 方向加权梯度实验（零训练）', '', '选参：每折只用其 3 个训练场景的 2D 投影角误差（视角加权）；测试列为留出场景，3D 角度只用于报告。GaT 不输出置信度，norm/flip 为代理量。', '',
         '## 每折选择结果', '', '| 折（测试场景） | 选中配置 | 训练场景 2D 角：选中 / A1 / 等权 | 测试 2D 角：选中 / A1 / 等权 | 测试 3D 角：选中 / A1 / 等权 |', '|---|---|---|---|---|']
for f, v in sel.items():
    t = v['test']
    lines.append(f"| {f} | `{v['selected']}` | {v['train_angle2d']:.2f} / {v['A1_train_angle2d']:.2f} / {v['equal_train_angle2d']:.2f} | "
                 f"{t['selected']['angle2d']:.2f} / {t['A1']['angle2d']:.2f} / {t['equal']['angle2d']:.2f} | {t['selected']['angle3d']:.2f} / {t['A1']['angle3d']:.2f} / {t['equal']['angle3d']:.2f} |")
lines += ['', '## 全部配置（各场景 2D 角 / 3D 角，3D 只作报告）', '', '| 配置 | ' + ' | '.join(SCENES) + ' | 四场景均值 3D 角 |', '|---|' + '---|' * 5]
for k, v in sorted(table.items(), key=lambda kv: np.mean([kv[1][s]['angle2d'] for s in SCENES])):
    lines.append(f'| `{k}` | ' + ' | '.join(f"{v[s]['angle2d']:.2f} / {v[s]['angle3d']:.2f}" for s in SCENES) + f" | {np.mean([v[s]['angle3d'] for s in SCENES]):.2f} |")
# correlation of confidence proxies with per-view error (report only)
if raw:
    pv = [(s['nrm'][i], s['flip'][i], s['psi'][i], np.degrees(np.arccos(np.clip(unit(s['G'][i]) @ s['u3'], -1, 1))))
          for s in samples if s['nrm'] is not None and s['u3'] is not None for i in range(len(s['psi']))]
    pv = np.array(pv); sp = lambda a, b: float(np.corrcoef(np.argsort(np.argsort(a)), np.argsort(np.argsort(b)))[0, 1])
    lines += ['', '## 置信度代理与逐视角 3D 方向误差的 Spearman 相关（只作报告）', '',
              f'- GaT 原始输出范数：{sp(pv[:, 0], pv[:, 3]):+.3f}（负值说明范数越大误差越小）',
              f'- 翻转 TTA 不一致度：{sp(pv[:, 1], pv[:, 3]):+.3f}', f'- 朝向角 ψ：{sp(pv[:, 2], pv[:, 3]):+.3f}', f'- n = {len(pv)} 个视角']
    lines.append(f"- GaT 重跑结果与缓存一致性：最大差 {max(x['cached_max_abs_diff'] for x in raw.values()):.2e}")
O.mkdir(parents=True, exist_ok=True)

# fused directions of each fold's selected config on its test scene (for the zero-training E1 3D check)
with (O / 'selected_directions.jsonl').open('w') as fh:
    for fold, v in sel.items():
        cfg = next(c for c in CFGS if name(c) == v['selected'])
        for s in samples:
            if s['scene'] != fold: continue
            w = weights(s, cfg); d = unit((w[:, None] * unit(s['G'])).sum(0)) if w.sum() > 0 else unit(unit(s['G']).mean(0))
            fh.write(json.dumps(dict(sample_id=s['sid'], fold=fold, config=v['selected'], direction=d.tolist())) + chr(10))
# full direction tables (all scenes) for every selected config, used by the A4 training (fold-specific config)
for cfgname in sorted({v['selected'] for v in sel.values()}):
    cfg = next(c for c in CFGS if name(c) == cfgname)
    with (O / f'directions_{cfgname}.jsonl').open('w') as fh:
        for s in samples:
            w = weights(s, cfg); d = unit((w[:, None] * unit(s['G'])).sum(0)) if w.sum() > 0 else unit(unit(s['G']).mean(0))
            fh.write(json.dumps(dict(sample_id=s['sid'], config=cfgname, direction=d.tolist())) + chr(10))
(O / 'grid.md').write_text('\n'.join(lines)); (O / 'grid.json').write_text(json.dumps(dict(table=table, selection=sel), indent=1))
print('\n'.join(lines[:14])); print(lines[-6:] if raw else '')
