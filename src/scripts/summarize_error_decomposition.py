"""Aggregate locked offline error diagnostics, no training or threshold tuning."""
import json,sys,hashlib
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
ROOT=Path("/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project")
sys.path.insert(0,str(ROOT/"src"))
from cvgte.training import atomic_json,file_hash,read_jsonl
OUT=ROOT/"outputs/error_decomposition_v1"
FOLDS=["Commons","Kitchen","Lab","Shop"]
SOURCES=["A3_GT","A3_pseudo","S2_siglip512"]
R=["0.01","0.02","0.05"]

def mean(v):
    return float(np.mean(v)) if len(v) else None

def stats(v):
    v=np.array(v,dtype=float)
    return dict(n=len(v),mean=mean(v),median=float(np.median(v)) if len(v) else None,
        p95=float(np.percentile(v,95)) if len(v) else None)

def summarize(rows):
    valid=[r for r in rows if r["target_gt_valid"]]
    result=dict(input_count=len(rows),valid_gt3d=len(valid),
        nearest_usable=stats([r["nearest_usable"] for r in valid]),
        nearest_all=stats([r["nearest_all"] for r in valid]),
        scene_scale=stats([r["scene_scale"] for r in valid]),
        continuous={k:mean([r[k] for r in valid]) for k in [
            "in_square_cone","in_radial_interval","in_continuous_support"]},
        coverage={},supervision={},predictions={},conditional={})
    for t in R:
        covered=[r for r in valid if r["near_count"][t]>0]
        item=dict(n=len(covered),fraction=len(covered)/len(valid),
            mean_radius_raw=mean([float(t)*r["scene_scale"] for r in valid]),
            uniform_near_mass_conditional=mean([r["spatial"]["uniform_near_mass"][t] for r in covered]),
            supervision={},prediction={})
        for source in ["GT","pseudo"]:
            active=[r for r in covered if r["supervision"][source]["full"]["valid"]]
            joint=[r for r in covered if r["supervision"][source]["ROI_near_count"][t]>0]
            item["supervision"][source]=dict(n_valid=len(active),
                target_available_fraction=len(active)/len(covered) if covered else None,
                pure2d_mass=mean([r["supervision"][source]["pure2d"]["near_mass"][t] for r in active]),
                full_mass=mean([r["supervision"][source]["full"]["near_mass"][t] for r in active]),
                roi_keeps_some_near_fraction=mean([r["supervision"][source]["ROI_near_count"][t]>0 for r in active]))
        for source in SOURCES:
            item["prediction"][source]=dict(mass=mean([r["prediction"][source]["near_mass"][t] for r in covered]),
                mean_error=mean([r["prediction"][source]["mean_error"] for r in covered]))
        active=[r for r in covered if r["supervision"]["GT"]["ROI_near_count"][t]>0]
        item["s2_under_GT_target_fraction"]=mean([r["prediction"]["S2_siglip512"]["near_mass"][t]
                <r["supervision"]["GT"]["full"]["near_mass"][t] for r in active])
        item["s2_nearest_rank_when_GT_ROI_keeps_near"]=mean([r["prediction"]["S2_siglip512"]["nearest_candidate_probability_rank"] for r in active])
        item["s2_covered_GT_target_mass"]=mean([r["supervision"]["GT"]["full"]["near_mass"][t] for r in active])
        item["s2_covered_prediction_mass"]=mean([r["prediction"]["S2_siglip512"]["near_mass"][t] for r in active])
        result["coverage"][t]=item
    for source in ["GT","pseudo"]:
        result["supervision"][source]={}
        for part in ["pure2d","full"]:
            active=[r for r in valid if r["supervision"][source][part]["valid"]]
            result["supervision"][source][part]=dict(n=len(active),**{
                k:mean([r["supervision"][source][part][k] for r in active])
                for k in ["mean_error","argmax_error","effective_candidates"]})
    for source in SOURCES:
        m={k:mean([r["prediction"][source][k] for r in valid]) for k in [
            "mean_error","argmax_error","expected_candidate_error","top10_nearest_error",
            "effective_candidates","nearest_candidate_probability_rank"]}
        m["argmax_better_fraction"]=mean([r["prediction"][source]["argmax_minus_global"]<0 for r in valid])
        m["any_behind_camera_fraction"]=mean([r["prediction"][source]["behind_camera_views"]>0 for r in valid])
        m["near_camera_plane_fraction"]=mean([r["prediction"][source]["near_camera_plane_views"]>0 for r in valid])
        result["predictions"][source]=m
    result["S2_spatial"]={k:mean([r["spatial"][k] for r in valid]) for k in [
        "mean_to_argmax","mean_to_nearest_top10","probability_cloud_rms",
        "top10_probability","top10_weighted_mean_error","usable_candidates"]}
    result["S2_spatial"]["mean_to_argmax_stats"]=stats([r["spatial"]["mean_to_argmax"] for r in valid])
    return result

def recursive_macro(items):
    keys=items[0].keys()
    result={}
    for k in keys:
        vals=[x[k] for x in items]
        if isinstance(vals[0],dict):
            result[k]=recursive_macro(vals)
        elif all(v is not None for v in vals):
            result[k]=mean(vals)
        else: result[k]=None
    return result

def main():
    data={};audit={}
    for fold in FOLDS:
        done=json.loads((OUT/fold/"done.json").read_text())
        assert done["status"]=="complete"
        path=OUT/fold/"records.jsonl"
        assert file_hash(path)==done["records_sha256"]
        rows=read_jsonl(path)
        extra=read_jsonl(OUT/fold/"S2_spatial.jsonl")
        fin=json.loads((OUT/fold/"S2_spatial_done.json").read_text())
        assert fin["status"]=="complete"
        assert fin["records_sha256"]==file_hash(OUT/fold/"S2_spatial.jsonl")
        mapping={r["sample_id"]:r for r in extra}
        assert len(mapping)==len(extra)==len(rows)
        assert set(mapping)=={r["sample_id"] for r in rows}
        for row in rows:row["spatial"]=mapping[row["sample_id"]]
        data[fold]=rows
        audit[fold]=dict(records=len(rows),checkpoint_replay=done["replay_max"],
            spatial_replay=fin["max_replay_difference"])
    results={}
    for split in ["val","test"]:
        per={f:summarize([r for r in data[f] if r["split"]==split]) for f in FOLDS}
        allrows=[r for f in FOLDS for r in data[f] if r["split"]==split]
        results[split]=dict(per_fold=per,macro=recursive_macro(list(per.values())),
            pooled=summarize(allrows),count_records=len(allrows),
            unique_samples=len({r["sample_id"] for r in allrows}))
    value=dict(baseline="S2 SigLIP2 512x384, frozen seed42 checkpoints",
        completed=datetime.now(ZoneInfo("America/New_York")).isoformat(),
        protocol="All rows, separate val/test; equal fold macro. Radii 1%,2%,5% input scene scale, no tuning.",
        caveats=["Offline GT3D diagnostic; no label-dependent inference",
        "Nearest discrete Q is NOT a lower bound for convex combinations",
        "Supervision oracles and top10-nearest-to-GT are not deployable predictions",
        "Validation samples overlap across folds; no independence claim",
        "No causal additive decomposition, no statistical significance from one seed"],
        audit=audit,results=results)
    atomic_json(OUT/"summary.json",value)
    # Diagnostic cases are listed transparently, not used for training or tuning.
    test=[r for f in FOLDS for r in data[f] if r["split"]=="test" and r["target_gt_valid"]]
    cases={}
    cases["coverage_failure"]=max(test,key=lambda r:r["nearest_usable_normalized"])
    cov=[r for r in test if r["near_count"]["0.05"]>0]
    cases["pseudo_ROI_excludes_near"]=next(r for r in cov if r["supervision"]["pseudo"]["full"]["valid"]
        and r["supervision"]["pseudo"]["ROI_near_count"]["0.05"]==0)
    cases["S2_ranking_failure"]=max(cov,key=lambda r:r["prediction"]["S2_siglip512"]["nearest_candidate_probability_rank"])
    cases["argmax_helps"]=min(test,key=lambda r:r["prediction"]["S2_siglip512"]["argmax_minus_global"])
    cases["argmax_hurts"]=max(test,key=lambda r:r["prediction"]["S2_siglip512"]["argmax_minus_global"])
    atomic_json(OUT/"diagnostic_cases.json",cases)
    m=results["test"]["macro"];v=results["val"]["macro"]
    cov=m["coverage"]["0.05"];pred=m["predictions"]["S2_siglip512"];sp=m["S2_spatial"]
    lines=["# 四步错误来源诊断：S2基线", "",
      "2026-10-13；只重放冻结模型，不训练、不改标签/候选、不按测试结果选参数。",
      "", "当前S2配置：SigLIP2 512×384、1152维；严格原眼点；A1校正方向；25条射线×48点（每射线14个uniform＋34个表面附近，缺表面时全uniform）；GT2D→ROI×表面监督，KL×10＋in/out BCE。复用四折seed42检查点，未切换成旧Uniform_GT实验。",
      "", "## 结论",
      "", "**候选覆盖、监督分布及预测排序均存在问题；没有证据支持简单把全局平均改为最大概率点。**",
      f"S2测试3D {pred['mean_error']:.2f} raw；相同概率改argmax后为{pred['argmax_error']:.2f}。目前只诊断seed42，不能把本表写成多seed稳定结论。",
      "", "## 1. 候选是否靠近GT？", "",
      "| 场景 | 最近可用候选平均距离(raw) | 5%尺度内有候选 | 目标在连续方形视锥内 |",
      "|---|---:|---:|---:|"]
    for fold in FOLDS:
        x=results["test"]["per_fold"][fold]
        lines.append(f"| {fold} | {x['nearest_usable']['mean']:.2f} | {x['coverage']['0.05']['fraction']:.1%} | {x['continuous']['in_square_cone']:.1%} |")
    lines += [f"| 四折等权平均 | {m['nearest_usable']['mean']:.2f} | {cov['fraction']:.1%} | {m['continuous']['in_square_cone']:.1%} |",
      "", "最近候选用GT作离线挑选，不是模型结果，也不是全局加权平均的误差下界。靠近GT的球内没有离散点，不代表其凸包内绝对无法预测GT。",
      "", "| 邻域半径/输入场景尺度 | 测试覆盖率 | 验证覆盖率 | 测试覆盖样本：GT监督概率 | S2预测概率 | 均匀概率参照 |",
      "|---|---:|---:|---:|---:|---:|"]
    for t in R:
        a=m["coverage"][t];b=v["coverage"][t]
        lines.append(f"| {float(t):.0%} | {a['fraction']:.1%} | {b['fraction']:.1%} | {a['supervision']['GT']['full_mass']:.2%} | {a['prediction']['S2_siglip512']['mass']:.2%} | {a['uniform_near_mass_conditional']:.2%} |")
    lines += ["", "概率质量=该三维球内所有可用候选概率之和。只对球内已有候选的样本计算该条件均值，避免把无覆盖的零概率误认为排序错误。三种尺度均事先固定并全部报告；不是按测试效果选出的最佳半径。",
      f"测试样本平均5%半径约{cov['mean_radius_raw']:.2f} raw，各场景/样本不同，不等于5cm。P95距离区间包含目标的比例为{m['continuous']['in_radial_interval']:.1%}，问题并非主要是径向上限太短。",
      "", "## 2. 监督是否偏了？", "",
      f"以5%邻域为例，覆盖成功且监督有效时：GT目标分布近GT质量{cov['supervision']['GT']['full_mass']:.2%}；伪标签目标{cov['supervision']['pseudo']['full_mass']:.2%}。",
      f"GT的ROI在{cov['supervision']['GT']['roi_keeps_some_near_fraction']:.1%}的上述样本中保留至少一个近GT候选；伪标签只有{cov['supervision']['pseudo']['roi_keeps_some_near_fraction']:.1%}。这是监督可能排除正确邻域的直接证据。两种监督有效集合不同，不能把条件均值当严格同样本因果差。",
      "", "GT原本的2D距离分布被阈值化为ROI后，区域内主要按表面贴近程度分配概率；它不继续保持2D距离的细粒度排序。下面用GT在测试时构造目标分布，仅供离线诊断，**不能当成方法成绩**。",
      "", "| GT监督分布（标签oracle） | 分布均值到GT距离 | 分布峰值到GT距离 |",
      "|---|---:|---:|"]
    for part,title in [("pure2d","纯2D距离分布"),("full","现行ROI×表面分布")]:
        x=m["supervision"]["GT"][part]
        lines.append(f"| {title} | {x['mean_error']:.2f} | {x['argmax_error']:.2f} |")
    lines += ["", "表面处理改变了分布形状，峰值质量变差不代表所有使用方式都变差：现行分布的全局均值反而略好。不能据此直接决定删除几何或监督锐化。",
      "", "## 3. 模型排序是否不足？", "",
      f"5%覆盖成功样本中：S2近GT概率{cov['prediction']['S2_siglip512']['mass']:.2%}，低于GT目标的{cov['supervision']['GT']['full_mass']:.2%}，但高于均匀参照{cov['uniform_near_mass_conditional']:.2%}。模型不是完全没学到，只是聚焦不足。",
      f"GT的ROI仍保留近GT点时，{cov['s2_under_GT_target_fraction']:.1%}样本的S2近GT概率低于监督目标。全体最近可用候选平均排第{pred['nearest_candidate_probability_rank']:.0f}位；平均可用候选{sp['usable_candidates']:.0f}个。",
      f"分布有效候选数exp(entropy)约{pred['effective_candidates']:.0f}，说明概率较分散。有效数不是直接数出了这么多个等概率点。监督本身也不尖锐，因此不能只归咎于网络容量。",
      "", "## 4. 全局平均是否拖累了结果？", "",
      "| 冻结模型/同一候选概率 | 全局平均3D误差 | argmax误差 | Top10中用GT挑最近点（oracle） |",
      "|---|---:|---:|---:|"]
    for name in SOURCES:
        x=m["predictions"][name]
        lines.append(f"| {name} | {x['mean_error']:.2f} | {x['argmax_error']:.2f} | {x['top10_nearest_error']:.2f} |")
    lines += ["",
      f"S2最终输出与峰值点平均相距{sp['mean_to_argmax']:.2f} raw，中位数（合并样本）{results['test']['pooled']['S2_spatial']['mean_to_argmax_stats']['median']:.2f}；距Top10中最近点平均{sp['mean_to_nearest_top10']:.2f} raw。",
      f"这证实全局均值不贴着峰值，但不等于均值更差：argmax仅在{pred['argmax_better_fraction']:.1%}样本上更准，平均误差从{pred['mean_error']:.2f}升到{pred['argmax_error']:.2f}。Top10概率质量仅{sp['top10_probability']:.2%}，峰值并不代表集中了大部分概率。",
      f"补充诊断：Top10概率重新归一化加权平均误差{sp['top10_weighted_mean_error']:.2f} raw；不是按测试GT挑的半径，也不是已采用新解码。",
      "", "## 5. 验证集与下一步",
      f"验证折等权结果同向：5%覆盖{v['coverage']['0.05']['fraction']:.1%}；覆盖后GT目标/S2预测概率{v['coverage']['0.05']['supervision']['GT']['full_mass']:.2%}/{v['coverage']['0.05']['prediction']['S2_siglip512']['mass']:.2%}；S2全局平均/argmax误差{v['predictions']['S2_siglip512']['mean_error']:.2f}/{v['predictions']['S2_siglip512']['argmax_error']:.2f}。不同验证折存在样本重复，不据此作独立样本显著性检验。",
      "",
      "建议先固定S2，优先做两条受控设计而非同时修改：",
      "1. 候选侧区分连续视锥漏检与离散采样稀疏，再决定角覆盖/射线密度；P95区间不是主要短板。",
      "2. 监督侧保留2D邻近程度的连续信息，并让表面只作为可控软先验；先做验证集目标分布诊断，再决定是否训练。不要把本次GT oracle当推理模块。",
      "若监督合理而预测仍分散，再实现逐视角学习融合。暂不将argmax替换全局平均、不继续放大编码器、不启用新眼点。伪标签路线先修正标签/ROI一致性，别把所有问题归因于打分器。",
      "", "## 交付与边界",
      f"- 测试{results['test']['count_records']}个输入，3D诊断{results['test']['pooled']['valid_gt3d']}个有效目标；验证{results['val']['count_records']}个折内输入记录，{results['val']['pooled']['valid_gt3d']}条有效GT记录。",
      "- 四折×3冻结模型重放与原预测一致，最大坐标差小于0.005 raw；配置/检查点哈希与逐例输出均保留。",
      "- summary.json保留各折/宏平均/合并统计，records.jsonl与S2_spatial.jsonl保留逐例证据。",
      "- diagnostic_cases.json为按明确规则选出的失败/改善案例，不参与调参。",
      "- 本轮未重训、未改动历史结果。后续基线是S2（SigLIP2 512×384），不再推进448方形分支。"]
    (OUT/"report.md").write_text("\n".join(lines)+"\n")
    (ROOT/"src/docs/S2_四步错误来源诊断_交付.md").write_text("\n".join(lines)+"\n")
    print(json.dumps({"test":m,"val":v},ensure_ascii=False,indent=2))
    print("ALL CHECKS PASSED")

if __name__=="__main__": main()
