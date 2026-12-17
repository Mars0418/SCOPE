"""CPU: NCOPY perturbed-direction candidate sets per MVGT train sample (val/test untouched).
Same sampler (WSE400, sigma 15) and the same head-frame rotation as the D1 pipeline."""
import sys,os,json,time,numpy as np,torch
from multiprocessing import get_context
from cvgte import factorial_inputs as fi
from experiments.c0400_ablation_v1 import data
from experiments.c0400_ablation_v1.prepare import rotated_condition,save_npz
from experiments.gaze_interaction_v1 import sampling
from .common import *
def init():torch.set_num_threads(1);sampling.CONFIG["sigma_degrees"]=15.
def one(args):
 fold,row=args;sid=row["sample_id"];c=dict(fi.cached(fold,sid))
 with np.load(row["cache_path"]) as z:a={k:z[k].copy() for k in ["proposal_cloud","K","RT","image_hw","depth_m","depth_valid"]}
 cloud=a.pop("proposal_cloud");recs=[]
 for k in range(NCOPY):
  p=cache(fold,sid,k)
  if p.exists():recs.append(dict(sample_id=sid,copy=k,status="exists"));continue
  d,deg=perturb(c["direction_world"],sid,k);cc=rotated_condition(c,d.astype(np.float32),a["RT"])
  pts,ids,_=sampling.select(cloud,c["eye_xyz"],d,c["distance_interval_m"],float(c["scene_scale_m"]),sid,400)
  mask=fi.input_mask(pts,a) if len(pts) else np.zeros(0,bool)
  v={k2:cc[k2] for k2 in data.CK};v.update(scene_scale_m=cc["scene_scale_m"],direction_world=np.asarray(d,np.float32),points=pts,mask=mask,perturb_deg=np.float32(deg))
  save_npz(p,v);recs.append(dict(sample_id=sid,copy=k,deg=deg,usable=bool(mask.any()),selected=len(pts)))
 return recs
def main(fold):
 rows=[r for r in data.rows("MVGT",fold) if r["split"]=="train"];w=int(os.environ.get("SLURM_CPUS_PER_TASK","8"));t=time.time();out=[]
 with get_context("spawn").Pool(w,initializer=init) as pool:
  for i,r in enumerate(pool.imap_unordered(one,[(fold,x) for x in rows],chunksize=2)):
   out+=r
   if i%100==0:print("PREP",fold,i,len(rows),round(time.time()-t),flush=True)
 d=OUT/"inputs"/fold;(d/"audit.jsonl").write_text("".join(json.dumps(x)+"\n" for x in out))
 write(d/"prepared.json",dict(status="complete",fold=fold,train_rows=len(rows),copies=NCOPY,max_deg=MAXDEG,records=len(out),seconds=time.time()-t,utc=now()))
 print("PREP_DONE",fold,flush=True)
if __name__=="__main__":main(FOLDS[int(sys.argv[1])])
