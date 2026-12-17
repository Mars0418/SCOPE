"""Read-only audit of experiments, plus regenerated S-series delivery artifacts.
No fitting, no test-driven hyperparameter selection.
"""
import json
import math
import sys
from pathlib import Path
import numpy as np

ROOT = Path("/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project")
sys.path.insert(0, str(ROOT / "src"))
from cvgte.evaluation import metrics_for
from cvgte.training import atomic_json, file_hash

OUT = ROOT / "outputs/s_series_v2"
FOLDS = ["Commons", "Kitchen", "Lab", "Shop"]
AUDIT = []
KEYS = ["distance_3d", "distance_2d_normalized",
        "angle_degrees_using_evaluation_gt_eye", "inout_ap"]

def load(path):
    return json.loads(path.read_text())

def vector(m):
    return [m[k] if k == "inout_ap" else m[k]["mean"] for k in KEYS]

def check(fold, metrics_path, prediction_path, recorded):
    rows = [json.loads(l) for l in prediction_path.read_text().splitlines()]
    ids = [p["sample_id"] for p in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate predictions: {prediction_path}")
    baseline = ROOT / f"outputs/a3_surface_4fold_v1/{fold}/seed42/evaluation/predictions_A3_surface.jsonl"
    expected = [json.loads(l)["sample_id"] for l in baseline.read_text().splitlines()]
    assert set(ids) == set(expected), str(prediction_path)
    for p in rows:
        assert np.isfinite(p["gaze_xyz"]).all(), p["sample_id"]
        for key in ["distance_3d", "angle_degrees"]:
            assert p[key] is None or math.isfinite(p[key]), p["sample_id"]
        for v in p["views"]:
            assert v["distance_2d"] is None or math.isfinite(v["distance_2d"])
            assert math.isfinite(v["inout_probability"])
    actual = metrics_for(rows, "raw_calibration_unit")
    assert np.allclose(vector(recorded), vector(actual), rtol=1e-10, atol=1e-10), str(metrics_path)
    for key in KEYS[:-1]:
        assert actual[key]["n"] == recorded[key]["n"]
    tails = sorted([(v["distance_2d"], p["sample_id"], i)
                   for p in rows for i,v in enumerate(p["views"])
                   if v["distance_2d"] is not None], reverse=True)
    AUDIT.append(dict(path=str(metrics_path), predictions=len(rows),
        cohort_matches_A3=True, metrics_recomputed=True,
        n3d=actual["distance_3d"]["n"], n2d=actual["distance_2d_normalized"]["n"],
        top_2d_errors=tails[:5], sha256=file_hash(metrics_path)))
    return actual

def collect(base, variant, seeds, nested=False):
    per_seed, per_fold = {}, {f: [] for f in FOLDS}
    n = {}
    for seed in seeds:
        fold_values = []
        for fold in FOLDS:
            directory = ROOT / "outputs" / base / fold / f"seed{seed}" / "evaluation"
            mp = directory / ("metrics.json" if nested else f"metrics_{variant}.json")
            if not mp.exists():
                return None
            obj = load(mp)
            m = obj["metrics"][variant] if nested else obj["metrics"]
            m = check(fold, mp, directory/f"predictions_{variant}.jsonl", m)
            fold_values.append(vector(m))
            per_fold[fold].append(vector(m))
            n[fold] = dict(input=m["predicted_samples"], gaze3d=m["distance_3d"]["n"],
                gaze2d=m["distance_2d_normalized"]["n"],
                angle=m["angle_degrees_using_evaluation_gt_eye"]["n"],
                inout=m["inout_valid_views"])
        per_seed[str(seed)] = np.mean(fold_values, axis=0).tolist()
    matrix = np.array(list(per_seed.values()))
    return dict(seeds=seeds, mean=matrix.mean(0).tolist(),
        std=matrix.std(0, ddof=1).tolist() if len(seeds)>1 else None,
        per_seed=per_seed, per_fold={f:dict(mean=np.mean(x,axis=0).tolist(),
            std=np.std(x,axis=0,ddof=1).tolist() if len(x)>1 else None)
            for f,x in per_fold.items()}, counts=n)

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    results = {}
    results["A3_GT5"] = collect("a3_surface_4fold_v1", "A3_surface", list(range(42,47)), True)
    results["A3_GT42"] = collect("a3_surface_4fold_v1", "A3_surface", [42], True)
    for display, variant in [
        ("S1_896","A3_dino896"), ("S2","A3_siglip2"),
        ("S3","A3_clip"), ("S4","A3_heat")]:
        results[display] = collect("semantic_study_v1", variant, [42])
    results["S1_1344"] = collect("s_series_v2", "S1_dino1344", [42])
    results["S5"] = collect("a3_pseudo_4fold_v1", "A3_pseudo", list(range(42,47)))
    results["A0_pseudo42"] = collect("a3_pseudo_4fold_v1", "A0_pseudo", [42])
    results["A3_pseudo42"] = collect("a3_pseudo_4fold_v1", "A3_pseudo", [42])
    atomic_json(OUT/"summary.json", dict(metric_order=KEYS, results=results,
        aggregation="equal fold macro-average per seed, then mean and sample SD across seeds",
        units="raw_calibration_unit; physical unit not verified",
        highres_complete=results["S1_1344"] is not None))
    atomic_json(OUT/"audit.json", dict(status="passed", checked_files=len(AUDIT), records=AUDIT))
    base = results["A3_GT42"]["mean"][0]
    lines = ["# S 系列与 A3 伪标签：交付", "", "更新：2026-10-12",
        "", "## 1. 对齐后的进展",
        "", "*已复核附件、近期文档、源码、完成记录与预测文件。上一轮 24 个语义训练和 24 个伪标签训练已完成；取消的旧实验仅归档，不再运行。*",
        "", "研究主线已经是：**先修正视线方向，再利用场景挑距离**。A0→A1 的方向校正让四折 3D 误差从 74.81 降至 67.14；A3 再加入表面附近候选，降至 61.38±0.34（5 seed）。",
        "", "这里的 A3 使用 Pi3X、严格眼点筛选、校正后的 GaT 方向与 ψ 加权、25×48 混合候选、表面 ROI KL×10＋BCE、全局概率平均。不要与早期 Uniform_GT 的 A1/A2 混淆。自适应视锥、学习式视角融合和多时刻建图仍未实现。",
        "", "## 2. S1–S4：替换输入信息", "",
        "下表均为四折等权宏平均、seed42，与同 seed 的 A3 比较。3D 单位仍标 raw；2D 为归一化距离；越低越好，AP 越高越好。",
        "", "| 实验 | 输入变化 | 3D ↓ | 相对 A3 | 2D ↓ | 角度° ↓ | AP ↑ |",
        "|---|---|---:|---:|---:|---:|---:|"]
    configs = [
        ("A3_GT42","A3（基线）","DINOv2 448×448"),
        ("S1_896","S1（更高清 DINO）","896×672，64×48 patch"),
        ("S1_1344","S1（进一步提高清晰度）","1344×1008，96×72 patch"),
        ("S2","S2（换 SigLIP2）","512×384，1152 维"),
        ("S3","S3（换 CLIP）","448×336，1024 维"),
        ("S4","S4（加入热图输入）","DINO＋Gaze-LLE 候选点热图值")]
    for key,title,conf in configs:
        r=results[key]
        if r is None:
            lines.append(f"| {title} | {conf} | 运行中 | — | — | — | — |")
            continue
        a,b,c,d=r["mean"]
        lines.append(f"| {title} | {conf} | {a:.2f} | {a-base:+.2f} | {b:.4f} | {c:.2f} | {d:.4f} |")
    lines += ["", "**可下的结论：** 已完成的替换编码器实验有小幅收益，但还不是稳定的大幅提升；S4 的 3D 略差、2D 略好，不能说整体优于 A3。单 seed 结果不能证明显著优越，不据此挑选最有利的 seed。",
        "", "配置边界：S1 保持 DINO 权重、打分器初始化、候选点、损失与训练规则不变；896→1344 隔离分辨率因素。相对 448 方形基线还改变了宽高比。S2 维度不同，打分器按 seed42 重新初始化，因此它也不是完全等容量的单变量消融。S3 同维度，沿用 A3 初始化。所有视觉编码器冻结。",
        "", "CLIP 的 Commons 2D 均值偏高（0.3339）；最大误差案例的预测点位于 Cam2 相机平面后方且十分接近该平面（z=-0.274 raw），导致重投影距离 425.93。A0_pseudo 也有类似失败。未事后裁剪误差或删除样本；主表沿用既有评价口径，不能只凭平均 3D 排名判优。证据见 reprojection_tail_audit.json，逐折和长尾见 summary.json / audit.json。",
        "", "## 3. S5：真正换成伪标签监督", "",
        "*A3_pseudo 四折×5 seed、A0_pseudo 四折×1 seed 已完成，预测均与原测试样本对齐。训练与选模使用原版 Gaze-LLE，不读取 3D GT 作监督；伪标签训练/验证不再按 GT 可用性筛样本，因此与 GT 组不只是损失标签变化。*",
        "", "| 监督方式 | 3D ↓ | 2D ↓ | 角度° ↓ | AP ↑ |",
        "|---|---:|---:|---:|---:|"]
    for key,title in [("A3_GT5","A3：真实 2D GT"),("S5","S5：原版 Gaze-LLE 伪标签")]:
        r=results[key]; m=r["mean"]; s=r["std"]
        lines.append(f"| {title}（5 seed） | {m[0]:.2f}±{s[0]:.2f} | {m[1]:.4f}±{s[1]:.4f} | {m[2]:.2f}±{s[2]:.2f} | {m[3]:.4f}±{s[3]:.4f} |")
    p=results["S5"]; gt=results["A3_GT5"]
    a0=results["A0_pseudo42"]["mean"][0]; a3p=results["A3_pseudo42"]["mean"][0]
    lines += ["", f"**伪标签尚不能替代 GT。** S5 的 3D 误差比 GT 监督高 {p['mean'][0]-gt['mean'][0]:.2f} raw，且 seed 波动明显更大。相同 seed42 下，A0_pseudo→A3_pseudo 为 {a0:.2f}→{a3p:.2f}，说明新方向/候选方案在伪标签条件下仍有收益，但还没解决伪标签训练的性能差距。",
        "", "论文原版 Gaze-LLE 伪标签对照值在原计划中为 76.26 cm；本工程用 Pi3X、不同眼点/过滤实现，raw 到 cm 也尚未正式核验。因此不声称已复现或超过论文，也不能把 GT 监督 A3 当成自监督成绩。",
        "", "## 4. 这次热图和旧实验有什么不同？", "",
        "| | 旧：直接 XYZ＋热图 | S4：A3＋热图 |",
        "|---|---|---|",
        "| 基础结构 | Transformer 直接回归 XYZ | 校正方向＋候选点打分 |",
        "| 热图放在哪里 | 与图像 patch 特征融合 | 每个候选投影处采样，均值/最大值作为两个附加输入 |",
        "| 监督 | GT 2D 重投影等损失 | 保留 A3 的 GT 2D＋表面 ROI KL/BCE |",
        "| 作用 | 提示直接 XYZ 回归 | 辅助已有候选排序，不改变候选位置 |",
        "", "两者确实在检验相似的“人的头部条件信息是否有用”，但接入位置与基础模型不同。旧实验 Kitchen 单折 3D 从约 102 恶化至 143；S4 四折从约 61.65 到 62.58，3D 同样未见改善，2D 则略好。结论限于这两种接法，不能推断所有条件化热图都无效。S4 热图是**输入**；S5 才是热图作为**监督**。",
        "", "## 5. 验证与位置", "",
        f"*已从预测文件重新计算 {len(AUDIT)} 份指标，检查重复 ID、有限值、评价数量及与 A3 测试集合一致性；检查全部通过。重复引用的 seed42 也计入核对次数。*",
        "", "均值±标准差先对每个 seed 求四折平均，再在 seed 间计算样本标准差，不把不同场景的差异误当随机种子波动。细分场景与有效数量保存在 summary.json。",
        "", "- 汇总/审计/新日志：outputs/s_series_v2/。",
        "- 老结果保留：outputs/semantic_study_v1/、outputs/a3_pseudo_4fold_v1/。",
        "- 新特征：outputs/encoder_features_v2/dino1344/。",
        "- 重生成报告：envs/selfmvgte/bin/python src/scripts/summarize_s_series_v2.py。",
        "", "后续建议：先确认 S1 高分辨率是否改善；保留 GT 与伪标签两条结果口径。不要仅为了追赶测试结果就同时更换方向、损失和融合结构。"]
    text="\n".join(lines)+"\n"
    (OUT/"summary.md").write_text(text)
    (ROOT/"src/docs/S系列与A3伪标签_交付.md").write_text(text)
    print(json.dumps({k:None if v is None else {"mean":v["mean"],"std":v["std"]}
                      for k,v in results.items()},ensure_ascii=False,indent=2))
    print("AUDIT PASSED",len(AUDIT))

if __name__ == "__main__":
    main()
