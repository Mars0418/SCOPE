"""Read-only: extract per-epoch raw/weighted loss terms from existing C0400 histories."""
import json
from pathlib import Path
O=Path("/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project/outputs")
runs={"GFIE_kl_s42":O/"gfie_c0400_v1/runs/kl/seed42/history.json"}
for f in ["Commons","Kitchen","Lab","Shop"]:
    for s in [42,43]:runs[f"MVGT4F_{f}_s{s}"]=O/f"gaze_visibility_count_v1/{f}/seed{s}/C0400/history.json"
for s in [42,43,44,45,46]:runs[f"MVGT811_s{s}"]=O/f"gaze_mixed400_best3d_v1/mixed/seed{s}/C0400/history.json"
out={}
for k,p in runs.items():
    if not p.exists():print("MISSING",k,p);continue
    h=[e for e in json.load(open(p)) if "train" in e]
    rows=[]
    for e in h:
        r=dict(epoch=e["epoch"])
        for sp in ["train","val"]:
            t=e[sp];r[sp]=dict(kl=t["kl"],bce=t["inout_bce"],dir=t["direction"],w_kl=10*t["kl"],w_bce=t["inout_bce"],w_dir=1.0*t["direction"],
              loss=t["loss"],inout_views=t["inout_views"],spatial=t["spatial_samples"],d3=t.get("distance_3d_cm"),ap=t.get("inout_ap"))
        rows.append(r)
    out[k]=rows
(O/"loss_weight_diag_v1").mkdir(exist_ok=True)
json.dump(out,open(O/"loss_weight_diag_v1/histories.json","w"),indent=1)
for k,rows in out.items():
    n=len(rows)
    for i in sorted(set([0,n//2,n-1])):
        r=rows[i];t=r["train"];v=r["val"];tot=t["w_kl"]+t["w_bce"]+t["w_dir"]
        print("%-20s ep%3d/%d TR kl=%.4f bce=%.4f dir=%.4f | KL%5.1f%% BCE%5.1f%% DIR%5.1f%% | VA kl=%.4f bce=%.4f dir=%.4f d3=%s ap=%s iov=%d/%d"%(
            k,r["epoch"],n,t["kl"],t["bce"],t["dir"],100*t["w_kl"]/tot,100*t["w_bce"]/tot,100*t["w_dir"]/tot,v["kl"],v["bce"],v["dir"],
            None if v["d3"] is None else round(v["d3"],2),None if v["ap"] is None else round(v["ap"],3),t["inout_views"],t["spatial"]))
