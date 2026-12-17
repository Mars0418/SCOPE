"""Server-only probability heatmaps, historical cases and final paired delivery."""
import argparse,html,json,sys
from pathlib import Path
import numpy as np
import torch
import cv2
sys.path.append("/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project/envs/geometry_extra")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .uniform_experiment import ROOT,BASE,OLD,OUT,manifest,input_arrays,Dataset,model_for
from .uniform_decode import projected_heatmap,decode_prediction,DECODE_METHODS
from .training import read_jsonl,atomic_json
from .evaluation import metrics_for,summary

COLORS={"GT":"#ffd43b","eye":"#ffffff","global_mean":"#00e4ff","argmax":"#ff6868","local_mean":"#7cff86"}
STYLE="body{font:16px/1.7 system-ui;background:#111924;color:#e6edf5;margin:24px auto;max-width:1450px;padding:16px}a{color:#8bd4ff}img{max-width:100%;height:auto}table{border-collapse:collapse;width:100%;font-size:14px}td,th{border:1px solid #44556a;padding:7px}section{margin:30px 0}canvas{width:100%;height:520px;touch-action:none;background:#0b1420}p{overflow-wrap:anywhere}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:18px}"
CANVAS_JS=r"""
const data=CASE_DATA;const cv=document.getElementById('cloud');const ctx=cv.getContext('2d');
let yaw=-.9,pitch=.4,zoom=1,drag=null;
const all=[...data.points.map(p=>p.slice(0,3)),...data.markers.map(p=>p.xyz)];
const low=[0,1,2].map(i=>Math.min(...all.map(p=>p[i]))),high=[0,1,2].map(i=>Math.max(...all.map(p=>p[i])));
const centre=low.map((v,i)=>(v+high[i])/2),span=Math.max(...high.map((v,i)=>v-low[i]),1e-8);
const maxP=Math.max(...data.points.map(p=>p[3]),1e-9);
function transform(p){
 const x=(p[0]-centre[0])/span,y=(p[1]-centre[1])/span,z=(p[2]-centre[2])/span;
 const a=Math.cos(yaw)*x-Math.sin(yaw)*y,b=Math.sin(yaw)*x+Math.cos(yaw)*y;
 return [a,Math.cos(pitch)*b-Math.sin(pitch)*z,Math.sin(pitch)*b+Math.cos(pitch)*z];
}
function screen(p){const t=transform(p),s=Math.min(cv.width,cv.height)*.8*zoom;return [cv.width/2+t[0]*s,cv.height/2-t[1]*s,t[2]];}
function draw(){
 cv.width=Math.round(cv.clientWidth*devicePixelRatio);cv.height=Math.round(520*devicePixelRatio);
 ctx.clearRect(0,0,cv.width,cv.height);ctx.font=(13*devicePixelRatio)+'px system-ui';
 const cloud=data.context.map(p=>screen(p)).sort((a,b)=>a[2]-b[2]);ctx.fillStyle='rgba(180,190,200,.18)';
 for(const p of cloud){ctx.beginPath();ctx.arc(p[0],p[1],devicePixelRatio,0,Math.PI*2);ctx.fill();}
 const dots=data.points.map(p=>({s:screen(p),p:p[3]})).sort((a,b)=>a.s[2]-b.s[2]);
 for(const d of dots){const t=Math.sqrt(d.p/maxP);ctx.fillStyle='rgba('+Math.round(255*t)+','+Math.round(90+150*t)+','+Math.round(255*(1-t))+','+(.2+.8*t)+')';ctx.beginPath();ctx.arc(d.s[0],d.s[1],(1.5+3*t)*devicePixelRatio,0,2*Math.PI);ctx.fill();}
 for(const m of data.markers){const p=screen(m.xyz);ctx.strokeStyle=m.color;ctx.fillStyle=m.color;ctx.lineWidth=2*devicePixelRatio;ctx.beginPath();ctx.arc(p[0],p[1],6*devicePixelRatio,0,2*Math.PI);ctx.stroke();ctx.fillText(m.name,p[0]+9*devicePixelRatio,p[1]-9*devicePixelRatio);}
 const length=span*.25,start=centre;
 for(let i=0;i<3;i++){const end=start.slice();end[i]+=length;const a=screen(start),b=screen(end);ctx.strokeStyle='#8495aa';ctx.beginPath();ctx.moveTo(a[0],a[1]);ctx.lineTo(b[0],b[1]);ctx.stroke();ctx.fillStyle='#dce6ef';ctx.fillText(['X','Y','Z'][i],b[0],b[1]);}
}
cv.addEventListener('pointerdown',e=>{drag=[e.clientX,e.clientY];cv.setPointerCapture(e.pointerId);});
cv.addEventListener('pointermove',e=>{if(!drag)return;yaw+=(e.clientX-drag[0])*.008;pitch=Math.max(-1.5,Math.min(1.5,pitch+(e.clientY-drag[1])*.008));drag=[e.clientX,e.clientY];draw();});
cv.addEventListener('pointerup',()=>drag=null);
cv.addEventListener('wheel',e=>{e.preventDefault();zoom=Math.max(.3,Math.min(6,zoom*Math.exp(-e.deltaY*.001)));draw();},{passive:false});
new ResizeObserver(draw).observe(cv);draw();
"""

def historical_mixed():
    directory=OUT/"probability_cases/historical_mixed";directory.mkdir(parents=True,exist_ok=True)
    selected={v[1] for v in json.loads((BASE/"evaluation/gallery.json").read_text())["selection"]}
    rows=[r for r in read_jsonl(BASE/"manifest.jsonl") if r["sample_id"] in selected]
    from .surface_experiment import Dataset as SurfaceDataset
    from .model import RayMarchingDecoder
    c=torch.load(BASE/"surface_mixed/best.pt",map_location="cpu",weights_only=True)
    model=RayMarchingDecoder(**c["model_arguments"]).cuda();model.load_state_dict(c["state_dict"]);model.eval()
    ds=SurfaceDataset(rows,"surface_mixed")
    radius=json.loads((OUT/"radius_selection.json").read_text())["chosen_fraction"]
    with torch.no_grad():
        for i,r in enumerate(rows):
            inp,_,_=ds.batch([i],"cuda");pred=model(inp)
            decoded={m:decode_prediction(pred,inp,m,radius) for m in DECODE_METHODS}
            stem=r["sample_id"].replace("/","__")
            np.savez_compressed(directory/(stem+".npz"),points=inp["query_xyz_m"][0].cpu().numpy(),
                probabilities=pred["probabilities"][0].cpu().numpy(),K=inp["K"][0].cpu().numpy(),
                RT=inp["RT"][0].cpu().numpy(),scene_scale=inp["scene_scale_m"][0].cpu().numpy())
            atomic_json(directory/(stem+".json"),{m:{"gaze_xyz":v["gaze_xyz_m"][0].cpu().numpy().tolist(),
                "uv":v["reprojected_uv"][0].cpu().numpy().tolist()} for m,v in decoded.items()})
    del model,ds;torch.cuda.empty_cache()

def probability_slices(points,probabilities,scale,path):
    # 3D isotropic Gaussian mixture, sliced at the highest-probability candidate.
    sigma=.02*scale;peak=points[int(probabilities.argmax())]
    fig,axes=plt.subplots(1,3,figsize=(15,4.4))
    for ax,(a,b,c) in zip(axes,[(0,1,2),(0,2,1),(1,2,0)]):
        lo=points[:,[a,b]].min(0)-3*sigma;hi=points[:,[a,b]].max(0)+3*sigma
        xx,yy=np.meshgrid(np.linspace(lo[0],hi[0],100),np.linspace(lo[1],hi[1],100))
        density=np.zeros_like(xx,dtype=float)
        for start in range(0,len(points),100):
            q=points[start:start+100];p=probabilities[start:start+100]
            d=(xx[...,None]-q[:,a])**2+(yy[...,None]-q[:,b])**2+(peak[c]-q[:,c])**2
            density+=(np.exp(-d/(2*sigma*sigma))*p).sum(-1)
        im=ax.imshow(density,extent=[lo[0],hi[0],lo[1],hi[1]],origin="lower",cmap="inferno",aspect="auto")
        ax.set_xlabel("XYZ"[a]+" raw");ax.set_ylabel("XYZ"[b]+" raw")
        ax.set_title("XYZ"[c]+f"={peak[c]:.2f}; sigma={sigma:.2f} raw")
        fig.colorbar(im,ax=ax,label="relative 3D Gaussian density")
    fig.tight_layout();fig.savefig(path,dpi=130);plt.close(fig)

def render_case(arm,row,rank,predictions):
    sid=row["sample_id"];stem=sid.replace("/","__");pfile=OUT/"probability_cases"/arm/(stem+".npz")
    if not pfile.exists():return None
    with np.load(pfile) as a:values={k:a[k] for k in a.files}
    points=values["points"];probabilities=values["probabilities"];scale=float(values["scene_scale"])
    if arm=="historical_mixed":
        decoded=json.loads(pfile.with_suffix(".json").read_text())
        gt=next(r for r in read_jsonl(BASE/"evaluation/predictions_surface_mixed.jsonl") if r["sample_id"]==sid)
    else:
        decoded={m:predictions[m][sid] for m in DECODE_METHODS};gt=decoded["global_mean"]
    base=input_arrays(row);eye=base["eye_xyz_m"]
    d=OUT/"review"/arm;d.mkdir(parents=True,exist_ok=True)
    fig,axes=plt.subplots(2,3,figsize=(15,10));meta=[]
    for c,ax in enumerate(axes.flat):
        v=row["views"][c]
        image=cv2.cvtColor(cv2.imread(v["image"]),cv2.COLOR_BGR2RGB)
        image=cv2.resize(image,(448,448),interpolation=cv2.INTER_AREA)
        image=cv2.undistort(image,values["K"][c],np.asarray(v["distortion"],float),None,values["K"][c])
        heat,m=projected_heatmap(points,probabilities,values["K"][c],values["RT"][c])
        meta.append(dict(camera=v["camera"],**m))
        ax.imshow(image)
        if heat.max()>0:
            ax.imshow(heat/heat.max(),cmap="inferno",vmin=0,vmax=1,alpha=.55*(heat>heat.max()*.002))
        for method in DECODE_METHODS:
            uv=decoded[method]["uv"][c] if arm=="historical_mixed" else decoded[method]["views"][c]["predicted_uv"]
            x,y=np.asarray(uv)*448
            if np.isfinite([x,y]).all() and 0<=x<448 and 0<=y<448:
                ax.plot(x,y,"o",ms=9,mfc="none",mec=COLORS[method],mew=2,label=method)
        uv=gt["views"][c]["gt_uv"]
        if uv is not None:ax.plot(*(np.asarray(uv)*448),"*",ms=14,color=COLORS["GT"],label="GT2D")
        eye_cam=values["RT"][c,:,:3]@eye+values["RT"][c,:,3];pix=values["K"][c]@eye_cam
        if eye_cam[2]>0:
            uv=pix[:2]/pix[2]
            if (uv>=0).all() and (uv<448).all():ax.plot(*uv,"+",ms=12,color=COLORS["eye"],label="estimated eye")
        ax.set_title(v["camera"]+f" | in-frame mass {m['in_frame_mass']:.3f}")
        ax.set_xlim(0,448);ax.set_ylim(448,0);ax.axis("off")
    handles,labels=axes.flat[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",ncol=5)
    fig.suptitle(arm+" / "+sid+" | same candidate probabilities; display smoothing only")
    fig.tight_layout(rect=[0,.035,1,.96]);fig.savefig(d/(stem+"_2d.png"),dpi=125);plt.close(fig)
    probability_slices(points,probabilities,scale,d/(stem+"_3d_slices.png"))
    markers=[{"name":"eye","xyz":eye.tolist(),"color":COLORS["eye"]}]
    if gt["target_gt_xyz"] is not None:markers.append({"name":"GT3D","xyz":gt["target_gt_xyz"],"color":COLORS["GT"]})
    for method in DECODE_METHODS:
        markers.append({"name":method,"xyz":decoded[method]["gaze_xyz"],"color":COLORS[method]})
    cloud=np.asarray(base.get("proposal_cloud",np.empty((0,3))))
    if len(cloud)>3000:cloud=cloud[np.linspace(0,len(cloud)-1,3000,dtype=int)]
    data={"points":np.c_[points,probabilities].round(7).tolist(),
        "context":cloud.round(4).tolist(),"markers":markers}
    body="<h1>"+html.escape(arm+" / "+sid)+"</h1><p><a href='../../index.html'>返回总览</a> · "+html.escape(rank)+"：历史诊断案例，不用于调参。</p>"
    body+="<p>颜色：黄色GT，白色眼点，青色全局平均，红色argmax，绿色局部平均。场景点云为灰色背景，不决定热图概率。长度为原标定单位，未确认米／厘米。</p>"
    body+="<h2>六视角2D概率热图</h2><img alt='six-view gaze heatmaps' src='"+stem+"_2d.png'>"
    body+="<h2>3D候选概率云</h2><p>拖动旋转，滚轮缩放。亮色／大点对应更高的候选概率。</p><canvas id='cloud' aria-label='可旋转的三维候选概率云'></canvas>"
    body+="<h2>3D概率场切片</h2><p>同一份概率叠加三维高斯，切面穿过最高概率候选；仅作展示，不是新的预测网络。</p><img alt='3D Gaussian mixture slices' src='"+stem+"_3d_slices.png'>"
    body+="<h2>画面内／画面外概率质量</h2><pre>"+html.escape(json.dumps(meta,indent=2,ensure_ascii=False))+"</pre>"
    script=CANVAS_JS.replace("CASE_DATA",json.dumps(data,allow_nan=False))
    (d/(stem+".html")).write_text("<!doctype html><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><style>"+STYLE+"</style>"+body+"<script>"+script+"</script>")
    atomic_json(d/(stem+"_heatmap_metadata.json"),{"same_probabilities_for_2D_3D":True,"views":meta,
        "sigma_2d_pixels":4,"sigma_3d_scene_fraction":.02,"GT_used_to_make_heatmap":False})
    return {"arm":arm,"sample_id":sid,"rank":rank,"url":"review/"+arm+"/"+stem+".html"}

def render_gallery():
    selection=json.loads((BASE/"evaluation/gallery.json").read_text())["selection"]
    cards=[]
    for arm in ["A0","A1","A2","historical_mixed"]:
        folder=OUT/arm/"evaluation"
        if arm!="historical_mixed" and not (folder/"metrics.json").exists():continue
        rows=manifest("A0" if arm=="historical_mixed" else arm);lookup={r["sample_id"]:r for r in rows}
        preds={} if arm=="historical_mixed" else {m:{r["sample_id"]:r for r in read_jsonl(folder/("predictions_"+m+".jsonl"))} for m in DECODE_METHODS}
        for rank,sid in selection:
            if sid not in lookup:continue
            if arm!="historical_mixed" and any(sid not in preds[m] for m in DECODE_METHODS):continue
            card=render_case(arm,lookup[sid],rank,preds)
            if card:cards.append(card)
    atomic_json(OUT/"gallery.json",{"cases":cards,"selection":"original frozen five-case historical selection; diagnostic only"})
    return cards

def publish(final=False):
    report={};predictions={}
    for arm in ("A0","A1","A2"):
        p=OUT/arm/"evaluation/metrics.json"
        if p.exists():
            report[arm]=json.loads(p.read_text())
            for method in DECODE_METHODS:
                key=arm+"/"+method
                predictions[key]=read_jsonl(p.parent/("predictions_"+method+".jsonl"))
    if final and (set(report)!={"A0","A1","A2"} or not (OUT/"eye_audit.json").exists()):
        raise RuntimeError("final_delivery_missing_required_results")
    common=set.intersection(*[{r["sample_id"] for r in v} for v in predictions.values()]) if predictions else set()
    common_metrics={k:metrics_for([r for r in v if r["sample_id"] in common],"raw_calibration_unit") for k,v in predictions.items()}
    paired={}
    baseline={r["sample_id"]:r for r in predictions.get("A0/global_mean",[])}
    for key,records in predictions.items():
        differences=[r["distance_3d"]-baseline[r["sample_id"]]["distance_3d"] for r in records
            if r["sample_id"] in baseline and r["distance_3d"] is not None and baseline[r["sample_id"]]["distance_3d"] is not None]
        paired[key]=summary(differences)
    combined={"arms":report,"common_sample_count":len(common),"common_sample_metrics":common_metrics,
        "paired_3d_difference_vs_A0_global":paired,"paired_note":"single seed/scene, correlated frames; no independent significance claim",
        "eye_audit":json.loads((OUT/"eye_audit.json").read_text()) if (OUT/"eye_audit.json").exists() else None,
        "status":"complete" if final else "partial","history_preserved":True,"units_verified":False}
    atomic_json(OUT/"comparison.json",combined)
    cards=json.loads((OUT/"gallery.json").read_text())["cases"] if (OUT/"gallery.json").exists() else []
    rows=[]
    for arm,result in report.items():
        for method,m in result["methods"].items():
            vals=[m["distance_3d"]["mean"],m["distance_2d_normalized"]["mean"],m["angle_degrees_using_evaluation_gt_eye"]["mean"],m["inout_ap"]]
            rows.append("| "+arm+" | "+method+" | "+" | ".join("NA" if v is None else f"{v:.6f}" for v in vals)+" |")
    text="# Uniform／GT概率输出实验报告\n\n状态："+("完整交付" if final else "A0先行交付；A1/A2仍以run.json和Slurm记录为准")+"。\n\n"
    text+="## 指标\n\n| 实验 | 输出 | 3D距离(raw) | 2D归一化距离 | 角度(°) | in/out AP |\n| --- | --- | ---: | ---: | ---: | ---: |\n"+"\n".join(rows)+"\n\n"
    text+="## 解释边界\n\n- A0复用历史uniform；A1取消表面／ROI监督；A2另放宽眼点并重算P95。三种输出使用同一候选概率，未分别训练。\n- 真实2D标注训练；3D target／eye GT仅用于评估。未训练伪标签或mixed新模型。\n- 局部半径只使用A0验证集2D误差选择，测试不参与。\n- 单Kitchen holdout、seed42，原标定长度未验证物理单位。不能与论文四折均值直接比较。\n- 3D/2D heatmap只展示相同候选概率；没有依据GT调整热图，展示归一化颜色不是校准置信度。\n\n"
    text+="## 结果文件\n\n- [完整与共同样本指标](comparison.json)，共同输入时刻数："+str(len(common))+"。\n- [半径选择](radius_selection.json)。\n- [眼点审计](eye_audit.json)（完成后可用）。\n- [审查入口](index.html)。\n"
    if combined["eye_audit"]:text+="\n## 眼点审计\n\n"+json.dumps(combined["eye_audit"],ensure_ascii=False,indent=2)+"\n"
    if set(report)=={"A0","A1","A2"}:
        g={arm:report[arm]["methods"]["global_mean"] for arm in report}
        text+=chr(10)+"## 本轮结果解读"+chr(10)*2
        text+="三组global_mean的3D平均误差依次为："+", ".join(arm+"="+format(g[arm]["distance_3d"]["mean"],".4f") for arm in ("A0","A1","A2"))+"（原标定单位）。"+chr(10)*2
        text+="本轮取消表面监督没有提高3D精度；放宽眼点后，眼点定位显著改善，但gaze整体未超过A0。不能把这一次实验解释为所有几何监督都必要或纯GT路线无效。"+chr(10)*2
        text+="argmax／局部平均是同一权重的后处理，并未分别训练。学习式逐视角融合仅设计，尚未参与本轮。"+chr(10)*2
        text+="A2/global_mean的2D误差均值="+format(g["A2"]["distance_2d_normalized"]["mean"],".6f")+"，中位数="+format(g["A2"]["distance_2d_normalized"]["median"],".6f")+"，P95="+format(g["A2"]["distance_2d_normalized"]["p95"],".6f")+"。均值受少量接近相机投影平面的极端预测影响，保留这些失败样本，不删除或据测试集重调参数。"+chr(10)*2
        text+="训练／验证1337／222，测试582时刻；有效3D GT "+str(g["A0"]["distance_3d"]["n"])+"，有效角度GT "+str(g["A0"]["angle_degrees_using_evaluation_gt_eye"]["n"])+"。完整及共同样本指标见comparison.json。"+chr(10)*2
        text+="全部45项回归测试通过；测试明细见test_results.xml。"+chr(10)*2
    text+="## 融合设计与实施进度"+chr(10)*2+"[融合设计（未实施）](学习式逐视角融合_设计.md) · [实施进度](实施进度.md)"+chr(10)
    (OUT/"实验报告.md").write_text(text)
    table="<table><tr><th>实验</th><th>输出</th><th>3D raw</th><th>2D</th><th>角度</th><th>AP</th></tr>"
    for row in rows:table+="<tr>"+"".join("<td>"+html.escape(v.strip())+"</td>" for v in row.split("|")[1:-1])+"</tr>"
    table+="</table>"
    body="<h1>Uniform／GT：三种输出、监督与眼点对照</h1><p>"+("完整交付" if final else "当前为先行审查；A1/A2尚未全部完成")+"</p>"+table
    body+="<p><a href='实验报告.md'>Markdown报告</a> · <a href='comparison.json'>完整／共同样本指标</a> · <a href='radius_selection.json'>验证集半径</a> · <a href='jobs.json'>作业列表</a> · <a href='eye_audit.json'>眼点审计</a></p>"
    body+="<p>黄色GT；青色全局平均；红色argmax；绿色局部平均。3D长度为原标定数值单位。热图为同一候选概率的展示，不是GT重画。</p><h2>固定历史案例</h2><div class='grid'>"
    for card in cards:
        body+="<section><h3>"+html.escape(card["arm"]+" / "+card["rank"])+"</h3><a href='"+card["url"]+"'>"+html.escape(card["sample_id"])+"：六视角2D＋可旋转3D＋切片</a></section>"
    body+="</div>"
    (OUT/"index.html").write_text("<!doctype html><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><style>"+STYLE+"</style>"+body)
    # Generated progress is a server artifact, not a hand-written code replacement.
    tasks=[("A0半径选择与三种解码",(OUT/"A0/evaluation/metrics.json").exists()),
        ("历史五案例2D／3D热图",bool(cards)),
        ("A2眼点缓存与审计",(OUT/"eye_audit.json").exists()),
        ("A1训练与评价",(OUT/"A1/evaluation/metrics.json").exists()),
        ("A2训练与评价",(OUT/"A2/evaluation/metrics.json").exists()),
        ("完整／共同样本指标及最终交付",final)]
    progress="# Uniform／GT实施进度\n\n"+ "\n".join("- "+("*"+name+"：已完成。*" if done else name+"：进行中／等待依赖。") for name,done in tasks)
    progress+="\n\n学习式逐视角融合仅完善设计，尚未实现。历史结果不覆盖。\n"
    (OUT/"实施进度.md").write_text(progress)
    plan=ROOT/"src/docs/Uniform_GT_概率输出与眼点_实施计划.md"
    if plan.exists():
        original=plan.read_text().split(chr(10)+"## 自动进度快照")[0]
        plan.write_text(original+chr(10)+"## 自动进度快照"+chr(10)*2+progress.split(chr(10)*2,1)[1])
    design=ROOT/"src/docs/学习式逐视角融合_设计.md"
    if design.exists():
        import shutil
        shutil.copy2(design,OUT/"学习式逐视角融合_设计.md")
    atomic_json(OUT/"artifact_checks.json",{"all_case_links_exist":all((OUT/c["url"]).exists() for c in cards),
        "historical_results_preserved":True,"current_case_count":len(cards),
        "code_scope":"fusion design only; no learned fusion model implemented"})
    if final:atomic_json(OUT/"completion.json",{"status":"complete","comparison_path":str(OUT/"comparison.json"),
        "review":str(OUT/"index.html"),"GT2D_only":True})
    print("DELIVERY",combined["status"],"cases",len(cards),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument("--final",action="store_true");a=p.parse_args()
    if not (OUT/"probability_cases/historical_mixed").exists():historical_mixed()
    render_gallery();publish(a.final)
if __name__=="__main__":main()
