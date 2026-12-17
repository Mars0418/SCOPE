"""No-training surface support audit, followed by official WSE on fixed/W2 cones."""
import sys,json,time,traceback,argparse,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
ROOT=Path("/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project")
sys.path.insert(0,str(ROOT/"src"))
from cvgte import surface_wse as sw
from cvgte.w3_sampling import inside
from cvgte.w3_candidate_study import input_mask
from cvgte.training import atomic_json,read_jsonl,file_hash
from cvgte.w_series import jsonl
AUDIT=ROOT/"outputs/cone_surface_audit_v1"
OUT=ROOT/"outputs/surface_wse_v1"
FOLDS=["Commons","Kitchen","Lab","Shop"]
VARIANTS=["fixed12","adaptive_W2"]
def nearest(points,target,scale):
    if target is None:return None
    points=np.asarray(points)
    if len(points)==0:return dict(nearest_raw=None,nearest_scale=None,covered1=False,covered2=False,covered5=False,n=0)
    d=float(np.linalg.norm(points-np.asarray(target),axis=1).min())
    return dict(nearest_raw=d,nearest_scale=d/scale,covered1=d<=.01*scale,covered2=d<=.02*scale,covered5=d<=.05*scale,n=len(points))
def inputs(fold=None):
    return [r for r in read_jsonl(AUDIT/"input_manifest.jsonl") if fold is None or r["fold"]==fold]
def targets():
    return {r["sample_id"]:r["gt"] for r in read_jsonl(AUDIT/"records.jsonl")}
def precheck(fold):
    gt=targets();records=[]
    for i,r in enumerate(inputs(fold)):
        sid=r["sample_id"]
        with np.load(r["cache_path"]) as a:cloud=a["proposal_cloud"].copy()
        finite=np.isfinite(cloud).all(1);cloud=cloud[finite]
        eye=np.array(r["eye"]);rho=np.linalg.norm(cloud-eye,axis=1);lo,hi=r["interval"]
        radial=(rho>=lo)&(rho<=hi);target=gt.get(sid)
        rec=dict(sample_id=sid,fold=fold,gt_valid=target is not None,source_points=len(cloud),
            cloud=nearest(cloud,target,r["scale"]),radial=nearest(cloud[radial],target,r["scale"]),variants={})
        for name,theta in [("fixed12",12.),("adaptive_W2",r["theta"])]:
            mask=inside(cloud,eye,r["direction"],theta,r["interval"])
            rec["variants"][name]=dict(theta=theta,pool_count=int(mask.sum()),pool=nearest(cloud[mask],target,r["scale"]))
        records.append(rec)
        if i%100==0:print("PRECHECK",fold,i,flush=True)
    jsonl(OUT/fold/"precheck.jsonl",records)
    return fold,len(records)
def process(fold):
    gt=targets();records=[];failed=[]
    pre={x["sample_id"]:x for x in read_jsonl(OUT/fold/"precheck.jsonl")}
    started=time.time()
    for i,r in enumerate(inputs(fold)):
        sid=r["sample_id"];rec=dict(sample_id=sid,fold=fold,gt_valid=sid in gt,variants={})
        with np.load(r["cache_path"]) as z:
            cloud=z["proposal_cloud"].copy()
            maps={k:z[k].copy() for k in ("K","RT","image_hw","depth_m","depth_valid")}
        for name,theta in [("fixed12",12.),("adaptive_W2",r["theta"])]:
            path=OUT/fold/"candidates"/name/(sid.replace("/","__")+".npz")
            path.parent.mkdir(parents=True,exist_ok=True)
            try:
                # Only input fields reach sampler. GT is looked up AFTER generating/saving the candidates.
                if path.exists():
                    with np.load(path) as z:
                        pts=z["points"];ids=z["source_indices"];valid=z["depth_supported"];meta=json.loads(str(z["metadata"]))
                    assert np.array_equal(pts,cloud[ids])
                else:
                    pts,ids,meta=sw.select_surface(cloud,r["eye"],r["direction"],theta,r["interval"],r["scale"],sid)
                    valid=input_mask(pts,maps) if len(pts) else np.empty(0,bool)
                    tmp=path.with_suffix(".tmp.npz")
                    with tmp.open("wb") as f:np.savez_compressed(f,points=pts,source_indices=ids,
                        depth_supported=valid,metadata=np.array(json.dumps(meta)))
                    tmp.replace(path)
                assert len(pts)==min(1200,meta["unique_cone_points"])
                assert len(np.unique(pts,axis=0))==len(pts)
                target=gt.get(sid)
                allmetric=nearest(pts,target,r["scale"]);validmetric=nearest(pts[valid],target,r["scale"])
                parent=pre[sid]["variants"][name]["pool"]
                if target is not None and parent["nearest_raw"] is not None and allmetric["nearest_raw"] is not None:
                    assert allmetric["nearest_raw"]>=parent["nearest_raw"]-1e-4
                rec["variants"][name]=dict(**meta,depth_supported=int(valid.sum()),all=allmetric,
                    supported=validmetric,candidate_file=str(path),file_sha256=file_hash(path))
            except Exception as exc:
                error=dict(sample_id=sid,variant=name,error=str(exc),traceback=traceback.format_exc())
                failed.append(error);rec["variants"][name]=dict(status="failed",error=str(exc),
                    all=nearest([],gt.get(sid),r["scale"]),supported=nearest([],gt.get(sid),r["scale"]))
        records.append(rec)
        if i%25==0:
            atomic_json(OUT/fold/"progress.json",dict(status="running",done=i+1,total=len(inputs(fold)),
                failures=len(failed),seconds=time.time()-started))
            print("WSE",fold,i+1,"failures",len(failed),flush=True)
    jsonl(OUT/fold/"records.jsonl",records);jsonl(OUT/fold/"failures.jsonl",failed)
    atomic_json(OUT/fold/"progress.json",dict(status="complete" if not failed else "complete_with_failures",
        done=len(records),total=len(records),failures=len(failed),seconds=time.time()-started))
    return fold,len(records),len(failed)
def brief(values,n):
    present=[v["nearest_raw"] for v in values if v["nearest_raw"] is not None]
    return dict(n=n,nonempty=len(present),empty=n-len(present),
        covered1=sum(v["covered1"] for v in values),covered2=sum(v["covered2"] for v in values),
        covered5=sum(v["covered5"] for v in values),coverage5=sum(v["covered5"] for v in values)/n,
        mean_nearest_raw_nonempty=float(np.mean(present)) if present else None)
def aggregate():
    pre=sum([read_jsonl(OUT/f/"precheck.jsonl") for f in FOLDS],[])
    records=sum([read_jsonl(OUT/f/"records.jsonl") for f in FOLDS],[])
    byid={x["sample_id"]:x for x in records}
    original={r["sample_id"]:r for r in read_jsonl(AUDIT/"records.jsonl")}
    def group(items):
        eligible=[x for x in items if x["gt_valid"]];n=len(eligible);res=dict(total_inputs=len(items),valid_gt=n,
            cached_cloud=brief([x["cloud"] for x in eligible],n),radial_cloud=brief([x["radial"] for x in eligible],n),variants={})
        for name in VARIANTS:
            selected=[byid[x["sample_id"]]["variants"][name] for x in eligible]
            allinput=[byid[x["sample_id"]]["variants"][name] for x in items]
            res["variants"][name]=dict(pool=brief([x["variants"][name]["pool"] for x in eligible],n),
                selected=brief([x["all"] for x in selected],n),supported=brief([x["supported"] for x in selected],n),
                all_input_shortfall=sum(x.get("shortfall",1200)>0 for x in allinput),
                all_input_empty=sum(x.get("selected",0)==0 for x in allinput),
                all_input_no_depth_support=sum(x.get("depth_supported",0)==0 for x in allinput),
                all_input_mean_points=float(np.mean([x.get("selected",0) for x in allinput])),
                exact1200=sum(x.get("selected",0)==1200 for x in allinput),
                failures=sum(x["status"]=="failed" for x in allinput))
            loss=dict(cache_not_near=0,radial_loss=0,cone_loss=0,sampling_loss=0,depth_support_loss=0,success=0)
            for x in eligible:
                y=byid[x["sample_id"]]["variants"][name]
                if not x["cloud"]["covered5"]:loss["cache_not_near"]+=1
                elif not x["radial"]["covered5"]:loss["radial_loss"]+=1
                elif not x["variants"][name]["pool"]["covered5"]:loss["cone_loss"]+=1
                elif not y["all"]["covered5"]:loss["sampling_loss"]+=1
                elif not y["supported"]["covered5"]:loss["depth_support_loss"]+=1
                else:loss["success"]+=1
            assert sum(loss.values())==n
            res["variants"][name]["coverage5_failure_decomposition"]=loss
            paired={}
            key="w1_candidate5" if name=="fixed12" else "w2_candidate5"
            for before,after,label in [(False,True,"gained"),(True,False,"lost"),(True,True,"both"),(False,False,"neither")]:
                paired[label]=sum(original[x["sample_id"]][key]==before and byid[x["sample_id"]]["variants"][name]["all"]["covered5"]==after for x in eligible)
            res["variants"][name]["vs_old_candidates_coverage5"]=paired
            spacing=[x for x in allinput if x.get("selected")==1200 and x.get("unique_cone_points",0)>1200]
            if spacing:
                res["variants"][name]["spacing_full_budget"]=dict(n=len(spacing),
                    wse_cv_mean=float(np.mean([x["selected_spacing"]["cv"] for x in spacing])),
                    random_cv_mean=float(np.mean([x["random_spacing"]["cv"] for x in spacing])),
                    wse_median_spacing=float(np.mean([x["selected_spacing"]["median"] for x in spacing])),
                    random_median_spacing=float(np.mean([x["random_spacing"]["median"] for x in spacing])))
        return res
    summary=dict(status="complete",training=False,model_accuracy_claim=False,
        overall=group(pre),folds={f:group([x for x in pre if x["fold"]==f]) for f in FOLDS},
        notes=["Coverage uses evaluation-only 3D GT, never sampler input.","Surface is cached filtered <=50k native retained Pi3X points, not the untruncated native output.",
        "Output is a subset, not surface reconstruction. Missing points are never filled with air or duplicates.",
        "Local kNN surface-area estimate and Euclidean distances are approximations; nearby separate surfaces and incomplete geometry remain limitations.",
        "No new model training, no loss/decode changes, W3/W4 remain stopped."])
    if any(summary["overall"]["variants"][v]["failures"] for v in VARIANTS):summary["status"]="complete_with_failures"
    atomic_json(OUT/"summary.json",summary)
    lines=["# 表面候选无训练检查与 Weighted Sample Elimination","",
        "*全量2150个输入处理完成；3D有效GT的1770例用于覆盖评价。未训练模型。*","",
        "同一W1融合方向、眼点、P95和Pi3X缓存。分别检查固定横纵±12°和既有W2角宽；不修改历史结果。",
        "作者2015方法的官方C++实现，三维坐标、二维表面域；alpha=8/beta=.65/gamma=1.5，使用原默认权重限制。",
        "表面积用局部16近邻估计，这是工程近似，不是论文提供的GT表面积；未根据测试结果调参。",
        "只选已有表面点；不足1200时保留实际数量，无空气补位、无重复。采样器无GT输入。","",
        "| 阶段（有近GT点） | 固定±12° | W2自适应 |","|---|---:|---:|"]
    overall=summary["overall"];n=overall["valid_gt"]
    for title,key in [("视锥内完整缓存表面","pool"),("WSE选点后","selected"),("WSE且有模型深度支持","supported")]:
        vals=[overall["variants"][v][key] for v in VARIANTS]
        lines.append("| "+title+" | "+" | ".join(f'{x["covered5"]}/{n} ({x["coverage5"]:.2%})' for x in vals)+" |")
    lines+=["",f'完整缓存点云5%覆盖：{overall["cached_cloud"]["covered5"]}/{n}；径向范围后：{overall["radial_cloud"]["covered5"]}/{n}。',
        "“5%附近”=距离不超过缓存场景尺度5%；不是输出准确率，不能替代训练评价。空池与缺测没有从分母删除。",
        "已有Pi3X原生密集点张量在历史预处理后未完整缓存；本次上界仅针对保留的点云，不能区分原模型缺失与旧过滤/预采样损失。","",
        "参考：[Cem Yuksel 2015](https://www.cemyuksel.com/research/sampleelimination/)；[官方实现](https://github.com/cemyuksel/cyCodeBase)。",
        "详细逐样本结果、短缺、失败及输入/代码哈希见本目录。"]
    (OUT/"report.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    rows=""
    for title,key in [("完整缓存点云","cached_cloud"),("径向范围内点云","radial_cloud")]:
        q=overall[key];rows+=f'<tr><td>{title}</td><td colspan="2">{q["covered5"]}/{n} ({q["coverage5"]:.2%})</td></tr>'
    for title,key in [("再限制到视锥","pool"),("WSE选点后","selected"),("再检查模型深度支持","supported")]:
        rows+='<tr><td>'+title+'</td>'+''.join(f'<td>{overall["variants"][v][key]["covered5"]}/{n} ({overall["variants"][v][key]["coverage5"]:.2%})</td>' for v in VARIANTS)+'</tr>'
    text='''<!doctype html><meta charset="utf-8"><title>WSE表面覆盖检查</title><style>body{font:17px/1.8 system-ui;max-width:1050px;margin:30px auto;padding:24px;color:#1c293e;background:#f5f7fb}table{border-collapse:collapse;width:100%;background:white}td,th{padding:12px;border-bottom:1px solid #ddd}pre{white-space:pre-wrap}</style><h1>WSE表面采样：无训练检查</h1><p>仅从已有Pi3X缓存表面选择候选，比较固定±12°与既有W2角宽。GT只用于检查；未训练打分器。</p><table><tr><th>阶段</th><th>固定±12°</th><th>W2自适应</th></tr>'''+rows+'</table><p>有近GT点 = 欧氏距离≤缓存场景尺度5%。这是候选覆盖，不是预测准确率。</p>'
    for v in VARIANTS:
        q=overall["variants"][v];text+=f'<h2>{v}</h2><p>全2150输入：恰好1200点 {q["exact1200"]}；不足1200点 {q["all_input_shortfall"]}（其中空池 {q["all_input_empty"]}）；没有任何深度支持点 {q["all_input_no_depth_support"]}；处理失败 {q["failures"]}。</p><p>覆盖损失逐阶段计数：{json.dumps(q["coverage5_failure_decomposition"],ensure_ascii=False)}</p>'
    text+='<p>原生完整Pi3X输出没有全部保留，本次“完整点云”指当前过滤/去重且最多5万点的缓存。不是严格等面积保证：表面积为kNN近似，距离为欧氏距离。点数不足不补空气点、不重复凑数。</p><p><a href="summary.json">完整指标JSON</a> · <a href="report.md">报告</a> · <a href="protocol.json">实现与输入协议</a> · <a href="../cone_review20/review/index.html">20例方向诊断</a></p>'
    (OUT/"index.html").write_text(text,encoding="utf8")
    print("WSE_COMPLETE",json.dumps(summary["overall"]),flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument("stage",choices=["precheck","sample","all","aggregate"]);args=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True);torch.set_num_threads(1)
    protocol=dict(config=sw.CONFIG,input_manifest_sha256=file_hash(AUDIT/"input_manifest.jsonl"),
        sources={str(p.relative_to(ROOT)):file_hash(p) for p in [Path(__file__),ROOT/"src/cvgte/surface_wse.py",ROOT/"src/cvgte/wse_surface.cpp",sw.LIB]},
        upstream={p.name:file_hash(p) for p in (ROOT/"src/third_party/cyCodeBase_wse").glob("*.h")},
        upstream_source="https://github.com/cemyuksel/cyCodeBase (official author-linked), header MIT notices retained")
    pp=OUT/"protocol.json"
    if pp.exists():assert json.loads(pp.read_text())==protocol,"Locked protocol/source changed; use new output directory."
    else:atomic_json(pp,protocol)
    if args.stage in ("precheck","all"):
        with ThreadPoolExecutor(max_workers=4) as ex:list(ex.map(precheck,FOLDS))
        atomic_json(OUT/"precheck_complete.json",dict(status="complete",inputs=2150,training=False))
        print("ALL_PRECHECK_COMPLETE",flush=True)
    if args.stage in ("sample","all"):
        assert json.loads((OUT/"precheck_complete.json").read_text())["status"]=="complete"
        with ThreadPoolExecutor(max_workers=4) as ex:list(ex.map(process,FOLDS))
    if args.stage in ("sample","all","aggregate"):aggregate()
    link=ROOT/"outputs/candidate_coverage_review_v1/surface_wse"
    if link.is_symlink():assert link.resolve()==OUT.resolve()
    else:assert not link.exists();link.symlink_to(OUT,target_is_directory=True)
if __name__=="__main__":main()

