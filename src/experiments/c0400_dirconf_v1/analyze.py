"""C0400-DC vs C0400 baseline (read-only). GFIE: DC seed42 vs 11518. MVGT: DC (evaluation_bestloss) vs historical KL C0400 (gaze_visibility_count_v1/evaluation).
python -m experiments.c0400_dirconf_v1.analyze [gfie|mvgt|all]"""
import sys,json,collections,numpy as np
from scipy.stats import wilcoxon
sys.path.insert(0,"/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project/src")
O="/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project/outputs";DC=O+"/c0400_dirconf_v1"
u=lambda v:v/np.linalg.norm(v)
ang=lambda a,b:float(np.degrees(np.arccos(np.clip(u(a)@u(b),-1,1))))
BINS=[(0,10,"0–10°"),(10,20,"10–20°"),(20,30,"20–30°"),(30,999,">30°")]
def grp(x):return next(n for a,b,n in BINS if a<=x<b)
def stats(e,a0,a1):
    e=np.asarray(e);return dict(n=len(e),mean=e.mean(),median=np.median(e),hit25=(e<25).mean(),hit50=(e<50).mean(),fail100=(e>100).mean(),init=np.mean(a0),final=np.mean(a1))
def wil(d):
    d=np.asarray(d);return float(wilcoxon(d).pvalue) if len(d)>10 and np.any(d!=0) else float("nan")
def table(P,lines,names):
    lines+=["| 配置 | n | 3D 均值 cm | 中位 cm | <25 cm | <50 cm | >1 m | 初始→最终方向° |","|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k in names:
        s=P[k];lines.append(f"| {k} | {s['n']} | {s['mean']:.2f} | {s['median']:.2f} | {100*s['hit25']:.1f}% | {100*s['hit50']:.1f}% | {100*s['fail100']:.1f}% | {s['init']:.2f}→{s['final']:.2f} |")
def group_table(R,lines,label):
    """R: list of dict(init,fb,fd,eb,ed) paired"""
    lines+=[f"按初始方向误差分组（{label}）：","| 初始误差 | n | 基线 初始→最终 | DC 初始→最终 | 最终方向 DC−基线 (p) | 3D 基线→DC cm | 3D 差 (p) | 基线被拉偏比例 | DC 被拉偏比例 |","|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    out={}
    for a,b,n in BINS:
        g=[r for r in R if a<=r["init"]<b]
        if not g:continue
        i=np.mean([r["init"] for r in g]);fb=np.array([r["fb"] for r in g]);fd=np.array([r["fd"] for r in g]);eb=np.array([r["eb"] for r in g]);ed=np.array([r["ed"] for r in g])
        I=np.array([r["init"] for r in g])
        o=dict(n=len(g),init=i,final_base=fb.mean(),final_dc=fd.mean(),p_dir=wil(fd-fb),e_base=eb.mean(),e_dc=ed.mean(),p_e=wil(ed-eb),worse_base=(fb>I).mean(),worse_dc=(fd>I).mean())
        out[n]=o
        lines.append(f"| {n} | {len(g)} | {i:.1f}→{fb.mean():.1f} | {i:.1f}→{fd.mean():.1f} | {fd.mean()-fb.mean():+.2f} ({o['p_dir']:.1e}) | {eb.mean():.1f}→{ed.mean():.1f} | {ed.mean()-eb.mean():+.2f} ({o['p_e']:.1e}) | {100*o['worse_base']:.0f}% | {100*o['worse_dc']:.0f}% |")
    return out
def gfie(lines):
    M={r["sample_id"]:r for r in json.load(open(O+"/gfie_c0400_v1/manifest.json"))}
    from experiments.gfie_c0400_v1.common import input_path
    def load(path):
        out={}
        for l in open(path):
            p=json.loads(l);sid=p["sample_id"];m=M[sid];z=np.load(input_path(sid))
            Eh=z["eye_xyz"].astype(float);d=z["direction_world"].astype(float);Eg=np.array(m["eye_cm"]);T=np.array(m["target_cm"]);G=np.array(p["gaze_xyz"])
            out[sid]=dict(err=p["err_cm"],init=ang(d,T-Eg),lit=ang(G-Eh,T-Eg),init_in=p["init_dir_deg"],final_in=p["final_dir_deg"])
        return out
    B=load(O+"/gfie_c0400_v1/runs/kl/seed42/predictions_test.jsonl");D=load(DC+"/gfie/runs/dc/seed42/predictions_test.jsonl")
    ids=sorted(set(B)&set(D));assert len(ids)==len(B)==len(D)
    P={}
    for k,X in [("C0400 (11518)",B),("C0400-DC",D)]:
        P[k]=stats([X[i]["err"] for i in ids],[X[i]["init"] for i in ids],[X[i]["lit"] for i in ids])
        P[k]["lit_median"]=np.median([X[i]["lit"] for i in ids]);P[k]["final_input_eye"]=np.mean([X[i]["final_in"] for i in ids])
    r=json.load(open(DC+"/gfie/runs/dc/seed42/result.json"));h=json.load(open(DC+"/gfie/runs/dc/seed42/history.json"))
    lines+=["## GFIE（KL，seed 42，测试隔帧子集）",f"DC 最佳轮 {r['best_epoch']}（训练 {len(h)-1} 轮）；基线 11518 最佳第 2 轮。方向列：初始 = GaT 方向 vs 标注方向（标注眼点→目标）；最终 = 文献口径（估计眼点→预测点 vs 标注方向）。",""]
    table(P,lines,list(P))
    lines+=["",f"文献口径角度：基线 {P['C0400 (11518)']['final']:.2f}°（中位 {P['C0400 (11518)']['lit_median']:.2f}°） → DC {P['C0400-DC']['final']:.2f}°（中位 {P['C0400-DC']['lit_median']:.2f}°）。"]
    d=np.array([D[i]["err"]-B[i]["err"] for i in ids]);da=np.array([D[i]["lit"]-B[i]["lit"] for i in ids])
    lines+=[f"按样本配对（DC−基线，n={len(ids)}）：3D 平均差 {d.mean():+.2f} cm，中位差 {np.median(d):+.2f} cm，DC 更好 {100*(d<0).mean():.1f}%，Wilcoxon p={wil(d):.2e}；文献角平均差 {da.mean():+.2f}°，p={wil(da):.2e}。",""]
    hist=h[-1].get("dc",{});lines+=[f"DC 参数（最后一轮）：width_alpha={[round(a,3) for a in hist.get('width_alpha',[])]}，嵌入末层范数 {hist.get('emb_norm',float('nan')):.3f}。",""]
    G=group_table([dict(init=B[i]["init"],fb=B[i]["lit"],fd=D[i]["lit"],eb=B[i]["err"],ed=D[i]["err"]) for i in ids],lines,"标注方向口径，GFIE 测试")
    lines.append("")
    return dict(overall={k:{a:float(b) for a,b in v.items()} for k,v in P.items()},paired=dict(mean=float(d.mean()),median=float(np.median(d)),better=float((d<0).mean()),p=wil(d),lit_mean=float(da.mean()),lit_p=wil(da)),groups=G)
def mvgt(lines):
    from cvgte import factorial_train as ft
    from cvgte.training import read_jsonl
    L={r["sample_id"]:r for r in read_jsonl(ft.ds.V2/"evaluation_only.jsonl")}
    FOLDS=["Commons","Kitchen","Lab","Shop"];SEEDS=[42,43]
    def load(d):
        diag={x["sample_id"]:x for x in read_jsonl(d+"/diagnostics.jsonl")};out={}
        for p in read_jsonl(d+"/predictions_global_mean.jsonl"):
            if p.get("status")!="predicted" or p.get("distance_3d") is None:continue
            sid=p["sample_id"];T=np.array(L[sid]["target_3d"]["xyz_m"]);E=np.array(p["estimated_eye_xyz"]);G=np.array(p["gaze_xyz"])
            out[sid]=dict(err=p["distance_3d"],final=ang(G-E,T-E),init=diag[sid]["initial_direction_error_degrees_input_eye"])
        return out
    B,D={},{}
    for f in FOLDS:
        for s in SEEDS:
            B[(f,s)]=load(f"{O}/gaze_visibility_count_v1/{f}/seed{s}/C0400/evaluation")
            try:D[(f,s)]=load(f"{DC}/mvgt/runs/dc/{f}/seed{s}/C0400/evaluation_bestloss")
            except FileNotFoundError:pass
    done=sorted(D);lines+=["## MVGT 四折留场景（无噪声 C0400 输入，KL；DC 按验证 loss 选模）",f"已完成 {len(done)}/8：{done}",""]
    if not done:return {}
    keys=["mean","median","hit25","hit50","fail100","init","final"];agg={}
    full=len(done)==8
    for k,X in [("C0400 KL 基线",B),("C0400-DC",D)]:
        S={fs:stats([X[fs][i]["err"] for i in X[fs]],[X[fs][i]["init"] for i in X[fs]],[X[fs][i]["final"] for i in X[fs]]) for fs in done}
        per_seed={m:[np.mean([S[(f,s)][m] for f in FOLDS if (f,s) in S]) for s in SEEDS if any((f,s) in S for f in FOLDS)] for m in keys};agg[k]=per_seed
    lines+=["汇总（每 seed 四场景等权，再双 seed 均值±标准差；基线只取与 DC 相同的已完成折）：","| 配置 | 3D 均值 cm | 中位 cm | <25 cm | <50 cm | >1 m | 初始→最终方向° |","|---|---:|---:|---:|---:|---:|---:|"]
    for k,ps in agg.items():
        f=lambda m,pct=False:(f"{100*np.mean(ps[m]):.1f}% ± {100*np.std(ps[m]):.1f}" if pct else f"{np.mean(ps[m]):.2f} ± {np.std(ps[m]):.2f}")
        lines.append(f"| {k} | {f('mean')} | {f('median')} | {f('hit25',1)} | {f('hit50',1)} | {f('fail100',1)} | {np.mean(ps['init']):.2f}→{f('final')} |")
    lines+=["","分场景（已完成 seed 平均）：","| 场景 | 基线均值 | DC 均值 | 基线中位 | DC 中位 | 基线 >1m | DC >1m | 基线方向° | DC 方向° | 配对差 cm (p) |","|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    R=[];allD=[]
    for f in FOLDS:
        ss=[s for s in SEEDS if (f,s) in D]
        if not ss:continue
        a={k:{m:np.mean([stats([X[(f,s)][i]["err"] for i in X[(f,s)]],[0],[X[(f,s)][i]["final"] for i in X[(f,s)]])[m] for s in ss]) for m in ["mean","median","fail100","final"]} for k,X in [("B",B),("D",D)]}
        dd=[]
        for s in ss:
            ids=sorted(set(B[(f,s)])&set(D[(f,s)]))
            for i in ids:
                dd.append(D[(f,s)][i]["err"]-B[(f,s)][i]["err"]);R.append(dict(init=B[(f,s)][i]["init"],fb=B[(f,s)][i]["final"],fd=D[(f,s)][i]["final"],eb=B[(f,s)][i]["err"],ed=D[(f,s)][i]["err"]))
        allD+=dd
        lines.append(f"| {f} | {a['B']['mean']:.1f} | {a['D']['mean']:.1f} | {a['B']['median']:.1f} | {a['D']['median']:.1f} | {100*a['B']['fail100']:.1f}% | {100*a['D']['fail100']:.1f}% | {a['B']['final']:.2f} | {a['D']['final']:.2f} | {np.mean(dd):+.2f} ({wil(dd):.1e}) |")
    d=np.array(allD);dir_d=np.array([r["fd"]-r["fb"] for r in R])
    lines+=["",f"按样本配对（DC−基线，同 sample 同 seed，n={len(d)}）：3D 平均差 {d.mean():+.2f} cm，中位差 {np.median(d):+.2f} cm，DC 更好 {100*(d<0).mean():.1f}%，Wilcoxon p={wil(d):.2e}；最终方向平均差 {dir_d.mean():+.2f}°，p={wil(dir_d):.2e}。",""]
    G=group_table(R,lines,"输入眼点口径，MVGT 测试，合并已完成折与 seed")
    lines.append("")
    return dict(done=[list(x) for x in done],agg={k:{m:[float(x) for x in v] for m,v in ps.items()} for k,ps in agg.items()},paired=dict(mean=float(d.mean()),median=float(np.median(d)),better=float((d<0).mean()),p=wil(d),dir_mean=float(dir_d.mean()),dir_p=wil(dir_d)),groups=G)
if __name__=="__main__":
    what=sys.argv[1] if len(sys.argv)>1 else "all";lines=[];res={}
    if what in("gfie","all"):res["gfie"]=gfie(lines)
    if what in("mvgt","all"):res["mvgt"]=mvgt(lines)
    print("\n".join(lines))
    def cv(o):
        if isinstance(o,dict):return {str(k):cv(v) for k,v in o.items()}
        if isinstance(o,(list,tuple)):return [cv(v) for v in o]
        return float(o) if isinstance(o,(np.floating,np.integer)) else o
    json.dump(cv(res),open(f"{DC}/analysis_{what}.json","w"),indent=1,ensure_ascii=False);open(f"{DC}/analysis_{what}.md","w").write("\n".join(lines)+"\n")
