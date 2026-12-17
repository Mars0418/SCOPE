"""Read completed W5.5/W8 runs; paired historical comparisons, no training."""
import argparse,json,statistics
from pathlib import Path
import numpy as np
from cvgte import w55_p95_ablation as a,w8_w1_person_view as b,w6_surface_train as w6
from cvgte.training import read_jsonl,atomic_json
from cvgte.evaluation import metrics_for
R=a.ROOT
OUT=R/"outputs/W55_W8_followup_v1"
KEYS=("distance_3d","distance_2d_normalized","angle_degrees_using_evaluation_gt_eye","inout_ap")
def val(m,k):return m[k] if k=="inout_ap" else m[k]["mean"]
def historical(fold,seed):
    return {
        "W1_seed42":a.w2.w1.OUT/fold/"evaluation/predictions_W1.jsonl",
        "W5_seed42":a.w5.run_dir(fold)/"evaluation/predictions_global_mean.jsonl",
        "W6_same_seed":(w6.run_dir(fold) if seed==42 else R/"outputs/W6_gt3d_unbounded_surface_seed43_v1"/fold/"seed43/W6")/"evaluation/predictions_global_mean.jsonl",
        "W7_same_seed":R/"outputs/W7_person_view_no_depth_v1"/fold/f"seed{seed}/W7/evaluation/predictions_global_mean.jsonl"}
def main():
    jobs=json.loads((OUT/"jobs.json").read_text());seeds=jobs["seeds"]
    result=dict(status="complete",seeds=seeds,per_fold={},per_seed_macro={},two_seed_summary={},availability={})
    for name,module in (("W55",a),("W8",b)):
        result["per_fold"][name]={};result["availability"][name]={}
        for seed in seeds:
            module.SEED=seed;per={}
            for fold in a.FOLDS:
                d=module.run_dir(fold);run=json.loads((d/"run.json").read_text())
                m=json.loads((d/"evaluation/metrics.json").read_text())
                assert run["status"]==m["status"]=="complete" and m["unexpected_failures"]==0
                expected=[r["sample_id"] for r in a.ds.rows_for(fold) if r["split"]=="test"]
                refs={k:read_jsonl(p) for k,p in historical(fold,seed).items()}
                preds={dec:read_jsonl(d/"evaluation"/f"predictions_{dec}.jsonl") for dec in a.METHODS}
                assert all([x["sample_id"] for x in v]==expected for v in [*refs.values(),*preds.values()])
                full={dec:metrics_for([x for x in v if x.get("gaze_xyz") is not None],"cm") for dec,v in preds.items()}
                comparisons={}
                for base,ref in refs.items():
                    comparisons[base]={}
                    for dec,pred in preds.items():
                        ids={x["sample_id"] for x in ref if x.get("gaze_xyz") is not None}&{x["sample_id"] for x in pred if x.get("gaze_xyz") is not None}
                        left=[x for x in ref if x["sample_id"] in ids];right=[x for x in pred if x["sample_id"] in ids]
                        comparisons[base][dec]=dict(n_common=len(ids),baseline=metrics_for(left,"cm"),current=metrics_for(right,"cm"),
                            paired_3d=a.ds.paired(left,right,"distance_3d"))
                per[fold]=dict(metrics=full,comparisons=comparisons,best_epoch=m["epoch"],
                    input_abstentions=m["input_abstentions"],expected=len(expected))
                result["availability"][name][f"{seed}:{fold}"]=dict(total=len(expected),successful=m["predicted_samples"],abstained=m["input_abstentions"])
            result["per_fold"][name][str(seed)]=per
            for dec in a.METHODS:
                result["per_seed_macro"].setdefault(name+":"+dec,{})[str(seed)]={k:float(np.mean([val(per[f]["metrics"][dec],k) for f in a.FOLDS])) for k in KEYS}
    for key,per in result["per_seed_macro"].items():
        result["two_seed_summary"][key]={k:dict(mean=statistics.mean(x[k] for x in per.values()),
            std_ddof1=statistics.stdev(x[k] for x in per.values()) if len(per)>1 else None) for k in KEYS}
    result["limitations"]=[
        "W55 vs W5 changes only P95 upper selection bound; near retained. Changed pool may alter WSE positions, support and target on those positions.",
        "W55 vs W6 also differs in near bound, if any points are excluded; check input audits before claiming loss-only.",
        "W8 retains exact W1 GT2D targets and epoch sampling but changes scorer/head conditioning/prediction depth mask together.",
        "W1/W5 historical references have seed42 only; seed43 is not a matched-seed baseline.",
        "Only two seeds, test-informed exploration; no statistical-significance claim."]
    atomic_json(OUT/"summary.json",result)
    lines=["# W5.5 / W8 四折补充实验","",
        "*所有已提交训练、评价和汇总完成。*","",
        "四折等权宏平均后，计算seed均值和样本标准差；原始坐标单位cm。","",
        "| 方法/输出 | 3D cm↓ | 2D↓ | 角度°↓ | AP↑ |","|---|---:|---:|---:|---:|"]
    for key,row in result["two_seed_summary"].items():
        parts=[f"{row[k]['mean']:.5f}"+(f" ± {row[k]['std_ddof1']:.5f}" if row[k]["std_ddof1"] is not None else "") for k in KEYS]
        lines.append("| "+key+" | "+" | ".join(parts)+" |")
    lines+=["","共同样本逐折对照见summary.json；不可直接拿不同成功样本范围的2D/AP作单因素结论。",""]+["- "+s for s in result["limitations"]]
    (OUT/"report.md").write_text("\n".join(lines)+"\n")
    print(json.dumps(result["two_seed_summary"]),flush=True)
if __name__=="__main__":main()
