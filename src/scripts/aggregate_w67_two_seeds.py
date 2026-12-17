"""Paired W6/W7 report: identical folds, seeds42/43, common successful IDs."""
from pathlib import Path
import json,sys
import numpy as np
ROOT=Path("/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project")
sys.path.insert(0,str(ROOT/"src"))
from cvgte import w6_surface_train as w6,w6_seed43_train as s43,w7_person_view_train as w7
from cvgte.training import read_jsonl,atomic_json
from cvgte.evaluation import metrics_for
OUT=ROOT/"outputs/W6_W7_two_seeds_v1"
SEEDS=(42,43)
KEYS=("distance_3d","distance_2d_normalized","angle_degrees_using_evaluation_gt_eye","inout_ap")
def directory(method,fold,seed):
    if method=="W6":return w6.run_dir(fold) if seed==42 else s43.run_dir(fold)
    return w7.OUT/fold/f"seed{seed}"/"W7"
def value(m,k):return m[k] if k=="inout_ap" else m[k]["mean"]
def main():
    byfold={};paired={};availability={}
    for fold in w6.FOLDS:
        expected=[r["sample_id"] for r in w6.ds.rows_for(fold) if r["split"]=="test"]
        predictions={};available={}
        for method in ("W6","W7"):
            for seed in SEEDS:
                d=directory(method,fold,seed)
                met=json.loads((d/"evaluation/metrics.json").read_text())
                assert met["status"]=="complete" and met["seed"]==seed and met["unexpected_failures"]==0
                for decode in ("global_mean","argmax"):
                    rows=read_jsonl(d/"evaluation"/("predictions_"+decode+".jsonl"))
                    assert [r["sample_id"] for r in rows]==expected
                    key=f"{method}:{seed}:{decode}";predictions[key]=rows
                    available[key]={r["sample_id"] for r in rows if r.get("gaze_xyz") is not None}
        common=set.intersection(*available.values())
        assert common,"No common supported test inputs"
        selected={k:[r for r in rows if r["sample_id"] in common] for k,rows in predictions.items()}
        byfold[fold]={k:metrics_for(rows,"cm") for k,rows in selected.items()}
        paired[fold]={str(seed):{decode:w6.ds.paired(selected[f"W6:{seed}:{decode}"],
            selected[f"W7:{seed}:{decode}"],"distance_3d") for decode in ("global_mean","argmax")} for seed in SEEDS}
        availability[fold]=dict(total=len(expected),common=len(common),common_ids=sorted(common),
            success={k:len(v) for k,v in available.items()})
    macros={};summary={}
    for method in ("W6","W7"):
        for decode in ("global_mean","argmax"):
            name=f"{method}:{decode}";macros[name]={}
            for seed in SEEDS:
                macros[name][str(seed)]={k:float(np.mean([value(byfold[f][f"{method}:{seed}:{decode}"],k) for f in w6.FOLDS])) for k in KEYS}
            summary[name]={k:dict(mean=float(np.mean([macros[name][str(s)][k] for s in SEEDS])),
                std_ddof1=float(np.std([macros[name][str(s)][k] for s in SEEDS],ddof=1))) for k in KEYS}
    result=dict(status="complete",seeds=list(SEEDS),folds=w6.FOLDS,per_fold=byfold,
        per_seed_four_fold_macro=macros,two_seed_macro_summary=summary,paired_3d=paired,availability=availability,
        candidate_policy="same frozen W6 seed42 XYZ across both methods/seeds",
        limitation="Two seeds, exploratory test-informed design. W7 changes scorer, person conditioning, and removes depth input/mask together; not isolated attention-only ablation.")
    atomic_json(OUT/"summary.json",result)
    lines=["# W6/W7：四折×两个seed结果","",
      "*16次正式训练及评价完成（W6 seed42原中断作业已恢复）。*",
      "四场景等权平均后，再计算seed42/43均值与样本标准差；共同成功样本配对。两个seed不足以证明统计显著。",
      "单位cm；最大概率与全局平均来自同一checkpoint、候选和预测概率。","",
      "| 方法/输出 | 3D cm↓ | 2D↓ | 角度°↓ | AP↑ |","|---|---:|---:|---:|---:|"]
    for name,stats in summary.items():
        cells=[f"{stats[k]['mean']:.5f} ± {stats[k]['std_ddof1']:.5f}" for k in KEYS]
        lines.append("| "+name+" | "+" | ".join(cells)+" |")
    lines+=["","W6保留原评分器和深度软遮挡；W7为目标人条件化逐视角融合，无深度图/残差/遮挡先验/深度有效mask，无邻域层。",
      "两组都保留角锥、无近远径向截断、Pi3X表面候选、冻结SigLIP2、GT3D分布KL10+BCE。",
      "同seed使用相同训练顺序；网络架构不同，不能声称初始权重逐参数相同。GT仅在loss/评价读入。"]
    (OUT/"report.md").write_text("\n".join(lines)+"\n")
    print(json.dumps(summary),flush=True)
if __name__=="__main__":main()
