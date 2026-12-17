"""Test evaluation (global_mean, argmax, local_mean saved; E_ref angles) and initial-direction sensitivity (0/10/20 deg, gt)."""
import json,numpy as np,torch
from cvgte.uniform_decode import decode_prediction
from cvgte import direction_swap_experiment as ds
from cvgte.training import read_jsonl
from experiments.c0400_ablation_v1 import data
from experiments.c0400_ablation_v1.model import build
from .common import *
M=["global_mean","argmax","local_mean"]
def ang(a,b):
 a=np.asarray(a,float);b=np.asarray(b,float);n=np.linalg.norm(a)*np.linalg.norm(b)
 return None if n<1e-12 else float(np.degrees(np.arccos(np.clip(a@b/n,-1,1))))
def stat(v):v=[x for x in v if x is not None];return dict(n=len(v),mean=float(np.mean(v)) if v else None,median=float(np.median(v)) if v else None,p90=float(np.percentile(v,90)) if v else None)
def evaluate(fold,variant,seed,selection):
 cfg=base_cfg(fold,seed);run=run_dir(fold,variant,seed);ck=run/(selection+".pt");c=torch.load(ck,map_location="cpu",weights_only=False)
 model,_=build(cfg.spec,seed);model.load_state_dict(c["state_dict"]);model.cuda().eval()
 test=data.Dataset(cfg,"test",labels=False);act=test.usable_indices();lab={r["sample_id"]:r for r in read_jsonl(ds.V2/"evaluation_only.jsonl")}
 out=run/("evaluation_"+selection);out.mkdir(exist_ok=True);rec={m:[] for m in M}
 with torch.inference_mode():
  for s in range(0,len(act),8):
   ix=act[s:s+8];x,_,ids=test.batch(ix,"cuda");p=model(x);dec={m:decode_prediction(p,x,m)["gaze_xyz_m"].cpu().numpy() for m in M}
   for j,sid in enumerate(ids):
    L=lab.get(sid,{});T=ds.valid_point(L.get("target_3d",{}));E=ds.valid_point(L.get("eye_3d",{}));d=x["direction_world"][j].cpu().numpy()
    for m in M:
     g=dec[m][j];rec[m].append(dict(sample_id=sid,gaze_xyz_cm=g.tolist(),distance_3d_cm=float(np.linalg.norm(g-T)) if T is not None else None,
       angle_deg=ang(g-E,T-E) if T is not None and E is not None else None,initial_angle_deg=ang(d,T-E) if T is not None and E is not None else None))
 res=dict(checkpoint=str(ck),checkpoint_sha256=sha(ck),epoch=c["epoch"],predicted=len(act),test_rows=len(test.rows),methods={})
 for m,rs in rec.items():
  (out/f"predictions_{m}.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rs))
  e=[r["distance_3d_cm"] for r in rs];res["methods"][m]=dict(distance_3d=dict(stat(e),gt1m=float(np.mean([v>100 for v in e if v is not None])*100)),angle=stat([r["angle_deg"] for r in rs]),initial_angle=stat([r["initial_angle_deg"] for r in rs]))
 write(out/"metrics.json",res);del model;torch.cuda.empty_cache();return res
