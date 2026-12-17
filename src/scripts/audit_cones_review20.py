"""Frozen four-fold cone audit + uniform random 20 outside-W1 cases. No training."""
import sys,json,html,hashlib
from pathlib import Path
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
ROOT=Path("/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project")
sys.path.insert(0,str(ROOT/"src"))
from cvgte import direction_swap_experiment as ds,w_series as w1,w2_adaptive_cone as w2
from cvgte.geometry import unit
from cvgte.direction_lookat import angle_deg
from cvgte.training import read_jsonl,atomic_json,file_hash
from cvgte.w_series import jsonl
OUT=ROOT/"outputs/cone_surface_audit_v1"
COL={"Cam1":"#00b6ce","Cam2":"#f99b18","Cam3":"#a355ed","Cam4":"#8c704c","Cam5":"#246dff","Cam6":"#d048a0","W1/W2":"#ee4057","S2":"#909090","GT":"#11a05c"}
def basis(g):
    g=unit(np.asarray(g,float));ref=np.array([0.,1.,0.]) if abs(g[1])<=.99 else np.array([1.,0.,0.])
    right=unit(np.cross(g,ref));return g,right,unit(np.cross(right,g))
def angles(v,g):
    g,right,up=basis(g);v=np.asarray(v,float)
    return np.degrees(np.arctan2([v@right,v@up],v@g))
def cone(v,g,theta):
    g,right,up=basis(g);z=float(np.asarray(v)@g)
    return bool(z>0 and max(abs(v@right),abs(v@up))<=z*np.tan(np.deg2rad(theta)))
def draw_case(r,out):
    fig,ax=plt.subplots(figsize=(9,7))
    g=np.array(r["direction"]);coords=[]
    for d in r["views"]:
        xy=angles(d["direction_world"],g);coords.append(xy)
        ax.scatter(*xy,s=85,color=COL[d["camera"]]);ax.annotate(d["camera"],xy,xytext=(6,6),textcoords="offset points",fontsize=10)
    for name,v,m,offset in [("W1/W2",g,"+",(6,7)),("S2",r["s2_direction"],"x",(6,-17)),("GT",r["gt_direction"],"*",(6,9))]:
        xy=angles(v,g);coords.append(xy);ax.scatter(*xy,s=180,color=COL[name],marker=m,zorder=4)
        ax.annotate(name,xy,xytext=offset,textcoords="offset points",fontsize=11)
    for half,color,label in [(12,"#344054","Fixed +/-12 deg"),(r["theta"],"#9ba3b0",f'W2 +/-{r["theta"]:.2f} deg')]:
        ax.add_patch(Rectangle((-half,-half),2*half,2*half,fill=False,linestyle="--",edgecolor=color,label=label))
    extent=max(15,r["theta"],float(np.abs(coords).max()))*1.22
    ax.set_xlim(-extent,extent);ax.set_ylim(-extent,extent);ax.set_aspect("equal");ax.grid(alpha=.18)
    ax.set(xlabel="Horizontal angle relative to W1/W2 (deg)",ylabel="Vertical angle relative to W1/W2 (deg)",
           title=r["sample_id"]+" | angular evidence, not target depth")
    ax.legend(loc="upper left",fontsize=10);fig.tight_layout();fig.savefig(out,dpi=145);plt.close(fig)
def summary(rows):
    n=len(rows);outside=[r for r in rows if not r["w1_inside_angle"]]
    rescued=[r for r in outside if r["w2_inside_angle"]]
    count=lambda key:sum(r[key] for r in rows)
    return dict(n=n,w1_inside=count("w1_inside_angle"),w2_inside=count("w2_inside_angle"),
        w1_outside=len(outside),rescued_angle=len(rescued),
        rescued_full_support=sum(r["radial_inside"] for r in rescued),
        rescued_near_candidate5=sum(r["w2_candidate5"] for r in rescued),
        rescued_new_candidate5=sum(r["w2_candidate5"] and not r["w1_candidate5"] for r in rescued),
        lost_angle=sum(r["w1_inside_angle"] and not r["w2_inside_angle"] for r in rows),
        w1_inside_full=count("w1_inside_full"),w2_inside_full=count("w2_inside_full"),
        w1_candidate5=count("w1_candidate5"),w2_candidate5=count("w2_candidate5"),
        rescue_fraction_of_outside=len(rescued)/len(outside) if outside else None,
        rescue_fraction_of_all=len(rescued)/n if n else None)
def main():
    OUT.mkdir(parents=True,exist_ok=True);review=OUT/"review";review.mkdir(exist_ok=True)
    labels={r["sample_id"]:r for r in read_jsonl(ds.V2/"evaluation_only.jsonl")}
    allrows=[];inputs=[];excluded=[];sources={}
    for fold in w1.FOLDS:
        records={r["sample_id"]:r for r in read_jsonl(w1.OUT/fold/"directions.jsonl")}
        cones={r["sample_id"]:r for r in read_jsonl(w2.OUT/fold/"cone_audit.jsonl")}
        covers={r["sample_id"]:r for r in read_jsonl(w2.OUT/fold/"evaluation/coverage.jsonl")}
        sources[str(ds.fold_dir(fold)/"manifest.jsonl")]=file_hash(ds.fold_dir(fold)/"manifest.jsonl")
        for row in ds.rows_for(fold):
            if row["split"]!="test":continue
            sid=row["sample_id"];d=records[sid];c=cones[sid]
            # cone audit schema is read below, never inferred from target location.
            theta=float(c["theta_degrees"])
            g=unit(np.array(d["direction_world"]));g2=ds.direction_table()[sid]
            with np.load(row["cache_path"]) as a:
                eye=a["eye_xyz_m"].copy();scale=float(a["scene_scale_m"]);interval=a["distance_interval_m"].copy()
            inp=dict(sample_id=sid,fold=fold,cache_path=row["cache_path"],eye=eye.tolist(),scale=scale,
                interval=interval.tolist(),direction=g.tolist(),theta=theta,
                cache_bytes=Path(row["cache_path"]).stat().st_size)
            inputs.append(inp)
            gt=ds.valid_point(labels.get(sid,{}).get("target_3d",{}))
            if gt is None:
                excluded.append(dict(sample_id=sid,reason="missing_or_invalid_target3D_GT"));continue
            v=gt-eye
            if not np.isfinite(v).all() or np.linalg.norm(v)<1e-8:
                excluded.append(dict(sample_id=sid,reason="undefined_GT_direction"));continue
            cv=covers[sid];inside1=cone(v,g,12);inside2=cone(v,g,theta)
            assert inside1==cv["W1"]["gt_inside_square_cone"] and inside2==cv["W2"]["gt_inside_square_cone"]
            radial=float(np.linalg.norm(v));within=bool(interval[0]<=radial<=interval[1])
            a=np.array([x["alpha"] for x in d["views"]]);directions=np.array([x["direction_world"] for x in d["views"]])
            old=np.maximum(np.cos(np.deg2rad([x["psi_deg"] for x in d["views"]])),0)+.15;old/=old.sum()
            views=[]
            for j,x in enumerate(d["views"]):
                remaining=np.delete(a,j)[:,None]*np.delete(directions,j,axis=0)
                fused=remaining.sum(0)
                leave=float(angle_deg(unit(fused),v)) if len(a)>1 and np.linalg.norm(fused)>1e-8 else None
                views.append(dict(x,camera="Cam"+str(x["camera_index"]+1),s2_alpha=float(old[j]),
                    error_deg=float(angle_deg(directions[j],v)),leave_out_error_deg=leave))
            allrows.append(dict(inp,gt=gt.tolist(),gt_direction=unit(v).tolist(),s2_direction=g2.tolist(),
                gt_angles=angles(v,g).tolist(),gt_forward=float(v@g),radial_gt=radial,radial_inside=within,
                w1_inside_angle=inside1,w2_inside_angle=inside2,w1_inside_full=inside1 and within,w2_inside_full=inside2 and within,
                w1_candidate5=cv["W1"]["covered_5pct"],w2_candidate5=cv["W2"]["covered_5pct"],
                w1_nearest_candidate_raw=cv["W1"]["nearest_all_candidates_raw"],
                w2_nearest_candidate_raw=cv["W2"]["nearest_all_candidates_raw"],
                w1_error_deg=float(angle_deg(g,v)),s2_error_deg=float(angle_deg(g2,v)),views=views))
    assert len(inputs)==len({x["sample_id"] for x in inputs})==2150
    eligible=sorted([r for r in allrows if not r["w1_inside_angle"]],key=lambda x:x["sample_id"])
    indices=np.random.default_rng(42).choice(len(eligible),size=20,replace=False)
    selected=[eligible[int(i)] for i in indices]
    protocol=dict(status="complete",seed=42,selection="Uniform without replacement over lexicographically sorted test IDs outside W1 square +/-12deg; no scene quota",
        eligible=len(eligible),total_test=len(inputs),valid_target3D=len(allrows),excluded=len(excluded),
        selected_ids=[r["sample_id"] for r in selected],selected_scenes=dict(Counter(r["fold"] for r in selected)),
        source_sha256=sources,code_sha256=file_hash(Path(__file__)),training=False,GT_usage="diagnostic eligibility, overlays and metrics only; not candidate generation")
    jsonl(OUT/"input_manifest.jsonl",inputs);jsonl(OUT/"records.jsonl",allrows);jsonl(OUT/"excluded.jsonl",excluded)
    atomic_json(OUT/"selection.json",protocol)
    stats=dict(total=summary(allrows),folds={f:summary([r for r in allrows if r["fold"]==f]) for f in w1.FOLDS},
        total_test=len(inputs),invalid_GT=len(excluded),coverage_threshold="Euclidean distance <= 0.05*cached scene scale; all old candidates",
        scope="pooled counts; each test case once; not four-fold macro average")
    atomic_json(OUT/"cone_summary.json",stats)
    blocks=[]
    fmt=lambda x:"—" if x is None else f"{x:.1f}°"
    for i,r in enumerate(selected):
        key=r["sample_id"].replace("/","__");draw_case(r,review/(key+".png"))
        rows="".join(f'<tr><td>{v["camera"]}</td><td>{v["raw_norm"]:.3f}</td><td>{v["psi_deg"]:.1f}°</td><td>{v["s2_alpha"]:.1%}</td><td>{v["alpha"]:.1%}</td><td>{v["error_deg"]:.1f}°</td><td>{fmt(v["leave_out_error_deg"])}</td></tr>' for v in r["views"])
        state="W2纳入角度范围" if r["w2_inside_angle"] else "W2仍在锥外"
        full="径向范围内" if r["radial_inside"] else "径向范围外"
        near="W2有5%近GT候选" if r["w2_candidate5"] else "W2无5%近GT候选"
        blocks.append(f'<section id="case{i+1}"><h2>{i+1:02d} · {html.escape(r["sample_id"])}</h2><p>{state} · {full} · {near} ｜S2方向误差 {r["s2_error_deg"]:.1f}°；W1/W2 {r["w1_error_deg"]:.1f}°</p><div class="scroll"><table><thead><tr><th>视角</th><th>原始长度</th><th>ψ</th><th>S2权重</th><th>W1/W2权重</th><th>单视角误差</th><th>移除此视角后</th></tr></thead><tbody>{rows}</tbody></table></div><img src="{key}.png" alt="{html.escape(r["sample_id"])} 方向图"></section>')
    head='''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>20例随机锥外方向诊断</title><style>
body{font:16px/1.6 system-ui,sans-serif;background:#f4f6fb;color:#1d2a40;max-width:1200px;margin:auto;padding:24px}
section{background:white;border:1px solid #dbe2ed;border-radius:12px;padding:22px;margin:22px 0}
table{width:100%;border-collapse:collapse;white-space:nowrap}th,td{padding:10px;border-bottom:1px solid #dde3ee;text-align:right}th:first-child,td:first-child{text-align:left}.scroll{overflow-x:auto}img{display:block;max-width:100%;width:900px;margin:20px auto 0}
h1,h2{line-height:1.35}a{color:#245eb5}.note{font-size:15px}nav{display:flex;gap:12px;flex-wrap:wrap}
</style><h1>20个随机锥外案例</h1>'''
    t=stats["total"]
    head+=f'<p>固定seed42，从四折测试集中GT不在W1固定横纵±12°视锥内的{len(eligible)}例中，无放回随机抽取20例；不按场景配额、不按改善程度挑选。场景分布：{html.escape(str(protocol["selected_scenes"]))}。</p>'
    head+=f'<p>全量有效3D GT：{t["n"]}；W1锥外：{t["w1_outside"]}；W2纳入角度：{t["rescued_angle"]}（原锥外的{t["rescue_fraction_of_outside"]:.1%}）；其中满足径向范围：{t["rescued_full_support"]}；其中W2有5%近GT候选：{t["rescued_near_candidate5"]}。</p>'
    head+='<p class="note">“移除后”只保留其他权重比例并重新归一化。只有一个有效视角时显示—。ψ不是独立头部姿态；长度不是已校准置信度。误差相对“输入眼点→3D目标GT”。方向图以W1/W2为中心；灰色×为S2，绿色★为GT。角度纳入、径向纳入和离散候选覆盖分别统计。</p><nav>'
    head+="".join(f'<a href="#case{i+1}">{i+1:02d} {r["fold"]}</a>' for i,r in enumerate(selected))+'</nav>'
    tail='<p><a href="../cone_summary.json">完整计数</a> · <a href="../selection.json">随机抽样协议</a> · <a href="../records.jsonl">逐样本数据</a></p></html>'
    (review/"index.html").write_text(head+"".join(blocks)+tail,encoding="utf8")
    link=ROOT/"outputs/candidate_coverage_review_v1/cone_review20"
    if link.is_symlink():assert link.resolve()==OUT.resolve()
    else:assert not link.exists();link.symlink_to(OUT,target_is_directory=True)
    print(json.dumps(stats,indent=2));print("SELECTED",protocol["selected_scenes"],flush=True)
if __name__=="__main__":main()

