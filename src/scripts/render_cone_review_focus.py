"""Same frozen random20, display-only zoom for extreme angular outliers."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
ROOT=Path("/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project")
sys.path.insert(0,str(ROOT/"src/scripts"))
from audit_cones_review20 import angles,COL
base=ROOT/"outputs/cone_surface_audit_v1"
records={r["sample_id"]:r for r in map(json.loads,(base/"records.jsonl").read_text().splitlines())}
selected=json.loads((base/"selection.json").read_text())["selected_ids"]
page=(base/"review/index.html").read_text()
modified=[]
for sid in selected:
 r=records[sid];g=r["direction"]
 pts=[(v["camera"],angles(v["direction_world"],g),"o") for v in r["views"]]
 pts += [("S2",angles(r["s2_direction"],g),"x"),("W1/W2",np.zeros(2),"+"),("GT",angles(r["gt_direction"],g),"*")]
 full=max(15,r["theta"],max(float(np.max(abs(p))) for _,p,_ in pts))*1.22
 focus=max(19,r["theta"]*1.4,float(np.max(abs(angles(r["gt_direction"],g))))*1.4)
 need=full>focus*1.65
 if not need:continue
 fig,ax=plt.subplots(figsize=(9,8))
 def draw(axis,lim,small=False):
  outside=[]
  for name,p,marker in pts:
   if max(abs(p))>lim:
    outside.append(name);continue
   axis.scatter(*p,s=(30 if small else 115) if marker=="o" else (60 if small else 230),
       c=COL[name],marker=marker,zorder=4)
   axis.annotate(name,p,xytext=(4,-14 if name=="S2" else 6),textcoords="offset points",
       fontsize=7 if small else 12)
  for half,color,label in [(12,"#344054","Fixed +/-12 deg"),(r["theta"],"#9ba3b0",f'W2 +/-{r["theta"]:.2f} deg')]:
   axis.add_patch(Rectangle((-half,-half),2*half,2*half,fill=False,linestyle="--",edgecolor=color,label=label))
  axis.set_xlim(-lim,lim);axis.set_ylim(-lim,lim);axis.set_aspect("equal");axis.grid(alpha=.18)
  return outside
 outside=draw(ax,focus)
 ax.legend(loc="upper left",fontsize=10)
 ax.set_xlabel("Horizontal angle relative to W1/W2 (deg)",fontsize=12)
 ax.set_ylabel("Vertical angle relative to W1/W2 (deg)",fontsize=12)
 ax.set_title(sid+" | cone-region zoom",fontsize=14,pad=14)
 ins=ax.inset_axes([.66,.67,.32,.30])
 draw(ins,full,True);ins.set_title("All directions (full range)",fontsize=9);ins.tick_params(labelsize=7)
 ins.set_facecolor("#f4f6fa")
 ax.text(0,-.14,"Outside main panel: "+", ".join(outside)+"; true positions are in the overview inset.",
    transform=ax.transAxes,fontsize=10)
 fig.subplots_adjust(bottom=.17,top=.9,left=.12,right=.96)
 filename=sid.replace("/","__")+"_focus.png"
 fig.savefig(base/"review"/filename,dpi=145);plt.close(fig)
 old=sid.replace("/","__")+".png"
 assert old in page
 page=page.replace(old,filename)
 modified.append(sid)
note='<p>方向图说明：极端离群方向会把视锥压得很小，因此部分图的主图放大视锥区域，右上小窗保留所有方向的真实角度；不截断或改变统计。每例仍只有一张方向图。</p>'
page=page.replace('<h1>20个随机锥外案例</h1>','<h1>20个随机锥外案例</h1>'+note)
(base/"review/index_focus.html").write_text(page)
(base/"review/focus_render.json").write_text(json.dumps(dict(source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
 selected_ids=selected,zoomed=modified,data_changed=False),indent=2))
print("FOCUS_RENDER",len(modified),flush=True)
