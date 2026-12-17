"""Read-only W1/W5 frozen-output audit. No training, label-driven sampling or tuning."""
from pathlib import Path
import json, hashlib, math, sys, html
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = Path("/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project")
OUT = R / "outputs/W1_W5_geometry_diagnostic_v1"
sys.path.insert(0, str(R / "src"))
from cvgte import w_series as w1, w5_surface_train as w5
FOLDS = list(w1.FOLDS)
COLORS = {"W1": "#2463a7", "W5": "#dd7945"}
def readj(p): return [json.loads(s) for s in Path(p).read_text().splitlines() if s.strip()]
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p, obj): p.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
def unit(v): return np.asarray(v, float) / np.linalg.norm(v)
def local(v, g):
    g = unit(g); ref = [0., 1., 0.] if abs(g[1]) <= .99 else [1., 0., 0.]
    right = unit(np.cross(g, ref)); up = unit(np.cross(right, g))
    return np.array([np.dot(v, right), np.dot(v, up), np.dot(v, g)])
def inside(v, half):
    t = math.tan(math.radians(half))
    return bool(v[2] > 0 and max(abs(v[0]), abs(v[1])) <= v[2] * t + 1e-10)
def gap(v, half):
    """Exact shortest spherical angle to the CLOSED square-cone direction set."""
    v = unit(v); t = math.tan(math.radians(half))
    if inside(v, half): return 0.
    candidates = [unit([sx*t, sy*t, 1.]) for sx in [-1, 1] for sy in [-1, 1]]
    for n in [[1, 0, -t], [-1, 0, -t], [0, 1, -t], [0, -1, -t]]:
        n = np.asarray(n, float)
        q = v - n * (v@n)/(n@n)
        if np.linalg.norm(q) > 1e-12:
            q = unit(q)
            if inside(q, half): candidates.append(q)
    return float(np.degrees(np.arccos(np.clip(max(v@q for q in candidates), -1., 1.))))
def tests():
    assert gap([0,0,1],12) == 0
    assert abs(gap([math.tan(math.radians(20)),0,1],12)-8)<1e-8
    rng = np.random.default_rng(196)
    for half in [5.,12.,30.]:
        t = math.tan(math.radians(half)); u = np.linspace(-t,t,4001)
        edges = np.concatenate([np.column_stack([np.full(len(u),s*t),u,np.ones(len(u))]) for s in [-1,1]] +
                               [np.column_stack([u,np.full(len(u),s*t),np.ones(len(u))]) for s in [-1,1]])
        edges /= np.linalg.norm(edges,axis=1,keepdims=True)
        for v in rng.normal(size=(100,3)):
            if inside(v, half): continue
            brute = np.degrees(np.arccos(np.clip(np.max(edges@unit(v)),-1,1)))
            exact = gap(v, half)
            assert -1e-6 <= brute-exact <= .02, (half,v,brute,exact)
    return {"axis_side_corner_and_behind_supported":True,"random_boundary_oracle_cases":300,
            "dense_boundary_directions":16004,"angular_tolerance_deg":.02}
def describe(x):
    a = np.asarray(x, float)
    if not len(a): return {"n":0}
    return {"n":len(a),"mean":float(a.mean()),"median":float(np.median(a)),
            "p90":float(np.percentile(a,90)),"p95":float(np.percentile(a,95)),
            "min":float(a.min()),"max":float(a.max())}
def summarize(rows):
    n = len(rows)
    result = {"n":n,"axis_angle_deg":describe([r["axis_angle_deg"] for r in rows]),
              "far_count":sum(r["radial_state"]=="far" for r in rows),
              "near_count":sum(r["radial_state"]=="near" for r in rows)}
    for model in ["W1","W5"]:
        outside = [r for r in rows if not r[model]["angular_inside"]]
        dr = np.array([r[model]["radial_error_cm"] for r in rows])
        result[model] = {
            "angular_outside":len(outside),"angular_outside_fraction":len(outside)/n,
            "outside_gap_deg":describe([r[model]["boundary_gap_deg"] for r in outside]),
            "joint_counts":{k:sum(r[model]["exclusion_category"]==k for r in rows) for k in
                ["inside","angular_only","far_only","angular_and_far","near_only","angular_and_near"]},
            "radial_error_cm":describe(dr),"radial_MAE_cm":float(np.abs(dr).mean()),
            "radial_abs_gt_50cm":int((np.abs(dr)>50).sum()),
            "3d_mean_cm":float(np.mean([r[model]["error_3d_cm"] for r in rows])),
            "candidate_coverage_5pct":sum(r[model]["nearest_candidate_cm"]<=.05*r["scale_cm"] for r in rows),
            "circular_same_half_outside":sum(r["axis_angle_deg"]>r[model]["half_deg"] for r in rows),
            "circular_same_solid_angle_outside":sum(r["axis_angle_deg"]>r[model]["equal_solid_angle_circle_half_deg"] for r in rows),
        }
    result["angular_rescued"] = sum(not r["W1"]["angular_inside"] and r["W5"]["angular_inside"] for r in rows)
    return result
def savefig(fig, name):
    fig.savefig(OUT/(name+".png"), dpi=160, bbox_inches="tight")
    fig.savefig(OUT/(name+".svg"), bbox_inches="tight")
    plt.close(fig)
def grouped(ax, categories, series, title, ylabel="Number of cases", annotate=True):
    x=np.arange(len(categories));width=.8/len(series)
    for j,(name,values) in enumerate(series.items()):
        bars=ax.bar(x+(j-(len(series)-1)/2)*width,values,width,label=name,
                    color=COLORS.get(name),alpha=.92)
        if annotate: ax.bar_label(bars,fontsize=8,padding=2)
    ax.set_xticks(x,categories);ax.set_title(title);ax.set_ylabel(ylabel)
    ax.grid(axis="y",alpha=.18);ax.set_axisbelow(True);ax.legend()
def histogram_counts(a,edges): return np.histogram(a,edges)[0].tolist()
def plots(rows, summary):
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    fig,axes=plt.subplots(1,2,figsize=(13,4.5))
    grouped(axes[0],[f+"\nN="+str(summary["scenes"][f]["n"]) for f in FOLDS],
        {m:[summary["scenes"][f][m]["angular_outside"] for f in FOLDS] for m in COLORS},
        "GT outside angular cone, by scene")
    keys=["inside","angular_only","far_only","angular_and_far"]
    grouped(axes[1],["Inside angle\nand radius","Angular\nonly","P95 far\nonly","Angular\n+ P95 far"],
        {m:[summary["pooled"][m]["joint_counts"][k] for k in keys] for m in COLORS},
        "Mutually exclusive failures | N=1770")
    fig.suptitle("W1 vs W5: wider support does not guarantee better prediction",fontsize=14)
    fig.tight_layout();savefig(fig,"01_exclusion_counts")
    edges=[0,2,5,10,20,40,180];labs=["(0,2]","(2,5]","(5,10]","(10,20]","(20,40]","(40,180]"]
    fig,axes=plt.subplots(2,3,figsize=(15,8))
    for ax,f in zip(axes.flat,["ALL"]+FOLDS):
        rr=rows if f=="ALL" else [r for r in rows if r["fold"]==f]
        series={}
        for m in COLORS:
            a=[r[m]["boundary_gap_deg"] for r in rr if not r[m]["angular_inside"]]
            series[m]=histogram_counts(np.nextafter(a,-np.inf),edges)
        grouped(ax,labs,series,f+" | OUTSIDE cases only")
        ax.set_xlabel("Minimum angular correction to square cone (deg)")
    axes.flat[-1].axis("off");axes.flat[-1].text(.02,.85,
        "Exact spherical distance to cone boundary.\nNot horizontal/vertical excess.\nInside cases have gap = 0 and are omitted.\n\nW1: fixed horizontal/vertical +/-12 deg.\nW5: sample-dependent square cone.\nSame gaze axis and input eye in both.",va="top",linespacing=1.8)
    fig.tight_layout();savefig(fig,"02_boundary_gap")
    edges=[0,5,10,12,15,20,30,45,90,180];labs=["0-5","5-10","10-12","12-15","15-20","20-30","30-45","45-90","90-180"]
    fig,axes=plt.subplots(2,3,figsize=(15,8))
    for ax,f in zip(axes.flat,["ALL"]+FOLDS):
        rr=rows if f=="ALL" else [r for r in rows if r["fold"]==f]
        grouped(ax,labs,{"W1/W5 shared":histogram_counts([r["axis_angle_deg"] for r in rr],edges)},f+" | N="+str(len(rr)))
        ax.set_xlabel("GT direction vs fused gaze axis (deg)");ax.tick_params(axis="x",labelrotation=35)
    axes.flat[-1].axis("off");axes.flat[-1].text(.02,.85,
        "Axis-angle error is identical for W1 and W5.\nGT direction uses INPUT eye, not GT eye.\n\nSquare cone is not a circular cone:\na 12-deg square corner reaches 16.73 deg\nfrom the axis.",va="top",linespacing=1.8)
    fig.tight_layout();savefig(fig,"03_axis_angle")
    fig,axes=plt.subplots(1,2,figsize=(13,4.5))
    ratios=np.array([r["radial_gt_cm"]/r["far_cm"] for r in rows])
    edges=[0,.25,.5,.75,1.,1.25,np.inf];labs=["0-.25",".25-.5",".5-.75",".75-1","1-1.25",">1.25"]
    grouped(axes[0],labs,{"Shared GT radial ratio":histogram_counts(ratios,edges)},"GT distance / P95 far bound")
    axes[0].set_xlabel("Euclidean distance from input eye, not camera Z")
    edges=[-np.inf,-100,-50,-20,-10,0,10,20,50,100,np.inf]
    labs=["<-100","-100:-50","-50:-20","-20:-10","-10:0","0:10","10:20","20:50","50:100",">=100"]
    grouped(axes[1],labs,{m:histogram_counts([r[m]["radial_error_cm"] for r in rows],edges) for m in COLORS},
            "Prediction radial error: negative = too close")
    axes[1].tick_params(axis="x",labelrotation=40);axes[1].set_xlabel("Predicted eye-target distance minus GT (cm)")
    fig.tight_layout();savefig(fig,"04_radial_distribution")
    fig,axes=plt.subplots(2,2,figsize=(13,8))
    for ax,f in zip(axes.flat,FOLDS):
        rr=[r for r in rows if r["fold"]==f]
        grouped(ax,labs,{m:histogram_counts([r[m]["radial_error_cm"] for r in rr],edges) for m in COLORS},f)
        ax.tick_params(axis="x",labelrotation=35);ax.set_xlabel("Signed radial prediction error (cm)")
    fig.tight_layout();savefig(fig,"05_radial_by_scene")
    fig,axes=plt.subplots(1,2,figsize=(13,4.5))
    grouped(axes[0],FOLDS,{m:[summary["scenes"][f][m]["candidate_coverage_5pct"]/summary["scenes"][f]["n"]*100
        for f in FOLDS] for m in COLORS},"Candidate within 5% of scene scale",ylabel="Coverage (%)",annotate=False)
    grouped(axes[1],FOLDS,{m:[summary["scenes"][f][m]["3d_mean_cm"] for f in FOLDS] for m in COLORS},
            "Final global-mean prediction error",ylabel="Mean 3D distance (cm)",annotate=False)
    fig.tight_layout();savefig(fig,"06_coverage_vs_final_error")
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    input_path=R/"outputs/cone_surface_audit_v1/records.jsonl"
    original=readj(input_path);sources={str(input_path):sha(input_path)}
    test_result=tests();predictions={};audits={}
    for f in FOLDS:
        w5.verify(f)
        audits[f]=w5.audit_table(f)
        for m,p in [("W1",w1.OUT/f/"evaluation/predictions_W1.jsonl"),
                    ("W5",w5.run_dir(f)/"evaluation/predictions_global_mean.jsonl")]:
            sources[str(p)]=sha(p);predictions[f,m]={r["sample_id"]:r for r in readj(p)}
        sources[str(w5.OUT/f/"protocol.json")]=sha(w5.OUT/f/"protocol.json")
    rows=[]
    for index,old in enumerate(original):
        sid=old["sample_id"];fold=old["fold"];audit=audits[fold][sid]
        assert np.allclose(old["direction"],audit["direction"],atol=1e-7)
        assert abs(old["theta"]-audit["theta"])<1e-8
        eye=np.array(old["eye"]);gt=np.array(old["gt"]);v=local(gt-eye,old["direction"]);r=float(np.linalg.norm(v))
        lo,hi=old["interval"];state="near" if r<lo else ("far" if r>hi else "inside")
        row={"sample_id":sid,"fold":fold,"input_eye_cm":old["eye"],"gt_cm":old["gt"],
             "scale_cm":old["scale"],"near_cm":lo,"far_cm":hi,"radial_gt_cm":r,"radial_state":state,
             "axis_angle_deg":float(np.degrees(np.arccos(np.clip(v[2]/r,-1,1))))}
        cp=w5.candidate_path(fold,sid)
        with np.load(cp) as a:
            points=a["points"];dist=np.linalg.norm(points-gt[None,:],axis=1)
            nearest5=float(dist.min());n5=len(points)
            valid_nearest5=float(dist[a["depth_supported"]].min()) if a["depth_supported"].any() else None
            # Numerical safety: tolerate float32 point / eye rounding at a boundary.
            assert np.linalg.norm(points-eye,axis=1).max() <= hi+1e-3
        for m,half,oldkey in [("W1",12.,"w1_inside_angle"),("W5",old["theta"],"w2_inside_angle")]:
            ok=inside(v,half);assert ok==old[oldkey]
            margin=gap(v,half)
            assert (margin==0)==ok
            p=predictions[fold,m][sid];xyz=np.array(p["gaze_xyz"])
            assert xyz.shape==(3,) and np.isfinite(xyz).all()
            radial_error=float(np.linalg.norm(xyz-eye)-r)
            actual=float(np.linalg.norm(xyz-gt))
            assert abs(actual-p["distance_3d"])<1e-4
            omega=4*math.asin(math.sin(math.radians(half))**2)
            eq_half=math.degrees(math.acos(1-omega/(2*math.pi)))
            cat=("inside" if state=="inside" else state+"_only") if ok else ("angular_only" if state=="inside" else "angular_and_"+state)
            row[m]={"half_deg":float(half),"equal_solid_angle_circle_half_deg":eq_half,
                    "angular_inside":ok,"boundary_gap_deg":margin,"exclusion_category":cat,
                    "radial_error_cm":radial_error,"error_3d_cm":actual,
                    "nearest_candidate_cm":old["w1_nearest_candidate_raw"] if m=="W1" else nearest5}
        row["W5"].update(candidate_count=n5,nearest_depth_supported_candidate_cm=valid_nearest5)
        rows.append(row)
        if index%300==0: print("AUDIT",index,len(original),flush=True)
    assert len(rows)==len({r["sample_id"] for r in rows})==1770
    summary={"date":"2026-10-19","units":"centimeters; historical raw/_m field names do not change units",
             "total_test_cases":2150,"valid_3d_GT_cases":1770,"missing_or_invalid_3d_GT":380,
             "aggregation":"pooled case counts, each held-out case once; not mean of scene percentages",
             "eye_reference":"input estimated eye, identical W1/W5; GT eye not used",
             "decoder":"global_mean, seed42, original saved predictions",
             "pooled":summarize(rows),"scenes":{f:summarize([r for r in rows if r["fold"]==f]) for f in FOLDS},
             "far_cases":[r for r in rows if r["radial_state"]=="far"],
             "tests":test_result,"source_sha256":sources,"script_sha256":sha(__file__),
             "caveats":["Diagnostic use of held-out GT only; no training or selection of new hyperparameters.",
                        "W1 vs W5 changes BOTH angle width and point sampling, not a single-module ablation.",
                        "Coverage uses nearest discrete candidate in either full set, not GT-dependent input filtering.",
                        "Nearest-candidate distance is NOT a lower bound on error of a weighted-mean decoder.",
                        "All historical cones are square; circular counts are offline diagnostic, not new model results."]}
    dump(OUT/"summary.json",summary)
    (OUT/"records.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False,allow_nan=False)+"\n" for r in rows),encoding="utf8")
    plots(rows,summary)
    print(json.dumps({"pooled":summary["pooled"],"scenes":summary["scenes"]},ensure_ascii=False,indent=2))
if __name__=="__main__":main()

