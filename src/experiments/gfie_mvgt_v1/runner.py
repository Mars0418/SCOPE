"""GFIE on MVGT: four frozen scene folds, each view evaluated independently.

No fallback from missing official weights to random initialization is permitted.
The cpu-smoke mode explicitly tests random architecture ONLY, never reports
scientific results or writes a training checkpoint.
"""
from __future__ import annotations
import argparse, collections, datetime, hashlib, json, math, os, random, sys, time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from . import data, model_bridge as bridge, metrics

ROOT=data.ROOT
OUT=ROOT/"outputs/gfie_mvgt_v1"
KEYS=("simg","himg","headloc","matrixT")
GT_KEYS=("sample_id","camera_id","scene","target_world_m","gt_eye_world_m","target_in_frame","gt_evaluable")
POLICY={
 "version":"gfie-mvgt-v1","folds":list(data.FOLDS),"seeds":[42,43],"mixed":False,
 "model":"official GFIE architecture, locally retrained full model; per-view RGB; shared six-view Pi3X geometry and triangulated estimated eye",
 "pretrained_source":"GFIE official architecture retrained on full official GFIE train; original author checkpoint inaccessible",
 "gfie_initialization":"both visual branches ImageNet ResNet50; original Gaze360 initialization unavailable; not an exact paper reproduction",
 "gfie_source_training_seed":235,
 "source_commit":bridge.OFFICIAL_COMMIT,"units":"metres internally; distance reporting centimetres",
 "test_manifest":"all inherited 12900 camera records; 10620 valid 3D GT entries; never filter input/output failures",
 "aggregation":"each camera record equal weight; no per-time averaging or view selection",
 "input_eye":"estimated head-box multi-view DLT, transformed to camera; GT eye is supervision/evaluation ONLY",
 "direction_supervision":"GT target minus GT eye, rotated world to camera",
 "heatmap_supervision":"existing undistorted 2D labels when location_valid",
 "loss":"official 10000*MSE_heatmap + 10*(1-cos direction), separate validity masks; out-of-frame heatmap masked",
 "decoder":"official 10%-image proposal around heatmap maximum; maximum direction cosine; invalid depth abstains",
 "augmentation":"official photometric distribution only; geometric crop/flip/jitter disabled explicitly",
 "optimizer":bridge.OFFICIAL_TRAINING,
 "selection":"lexicographic validation success@50cm then success@25cm then coverage then conditional mean3D; fixed GT denominator",
 "diagnostic_checkpoints":["best_3d.pt","best_loss.pt"],
 "primary_checkpoint":"best_success.pt",
 "nodes":["gpu03","gpu07"],
}

def atomic_json(path,obj):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 tmp=path.with_name(path.name+".tmp");tmp.write_text(json.dumps(obj,indent=2,allow_nan=False));tmp.replace(path)
def jsonl(path,rows):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 tmp=path.with_name(path.name+".tmp")
 with tmp.open("w") as f:
  for row in rows:f.write(json.dumps(row,allow_nan=False)+"\n")
 tmp.replace(path)
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def seed_all(seed):
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
 torch.backends.cudnn.benchmark=False
def source_hashes():
 return {p.name:bridge.sha256(p) for p in Path(__file__).parent.glob("*.py")}
def frozen_rows(fold,split):
 path=OUT/"data"/fold/(split+".jsonl")
 if not path.exists():raise RuntimeError("Run data prepare first")
 return [json.loads(l) for l in path.read_text().splitlines()]
def format_raw(raw,training=False,rng=None):
 return bridge.format_input(raw["rgb"],raw["depth_m"],raw["K"],raw["eye_camera_m"],
  raw["head_bbox_xyxy"],training=training,rng=rng,head_rgb=raw["head_rgb"])

class Views(Dataset):
 def __init__(self,rows,training=False,seed=42,epoch=0):
  self.rows=rows;self.training=training;self.seed=seed;self.epoch=epoch
 def __len__(self):return len(self.rows)
 def __getitem__(self,i):
  row=self.rows[i];raw,reason=data.load_input(row)
  item={"row":row,"raw":raw,"reason":reason}
  if raw is None:return item
  rng=np.random.default_rng(self.seed*1000003+self.epoch*100003+i)
  x=format_raw(raw,self.training,rng)
  heat=torch.zeros(64,64);hv=bool(row["location_valid"])
  if hv:heat=bridge.make_heatmap(row["gt_uv_normalized"])
  target=np.zeros(3,np.float32);dv=False
  if row["target_world_m"] is not None and row["gt_eye_world_m"] is not None:
   direction=np.asarray(row["target_world_m"])-row["gt_eye_world_m"]
   n=float(np.linalg.norm(direction))
   if np.isfinite(n) and n>1e-10:
    target=(raw["RT_m"][:,:3]@(direction/n)).astype(np.float32);dv=True
  item.update(x=x,heat=heat,direction=torch.from_numpy(target),hv=hv,dv=dv)
  return item
def collate(items):return items
def loader(rows,training=False,seed=42,epoch=0,batch=32,workers=2):
 ds=Views(rows,training,seed,epoch)
 g=torch.Generator().manual_seed(seed+epoch)
 return DataLoader(ds,batch_size=batch,shuffle=training,num_workers=workers,
  collate_fn=collate,generator=g,persistent_workers=False)
def forward_items(model,items,device):
 x={k:torch.stack([i["x"][k] for i in items]).to(device) for k in KEYS}
 return model(*(x[k] for k in KEYS))
def loss_items(p,items,device):
 return bridge.original_loss(p,torch.stack([i["heat"] for i in items]).to(device),
  torch.stack([i["direction"] for i in items]).to(device),
  [i["hv"] for i in items],[i["dv"] for i in items])
def add_loss(total,l):
 for name,count in [("heatmap_mse","heatmap_count"),("direction_cosine","direction_count")]:
  n=l[count];total[name]+=float(l[name].detach())*n;total[count]+=n
def finish_loss(t):
 h=t["heatmap_mse"]/max(1,t["heatmap_count"]);d=t["direction_cosine"]/max(1,t["direction_count"])
 return dict(loss=10000*h+10*d,heatmap_mse=h,direction_cosine=d,
  heatmap_count=t["heatmap_count"],direction_count=t["direction_count"])

def evaluate(model,rows,device,batch=32,workers=2,progress_path=None):
 model.eval();predictions=[];tot=collections.defaultdict(float);start=time.time()
 with torch.no_grad():
  for items in loader(rows,batch=batch,workers=workers):
   good=[i for i in items if i["raw"] is not None]
   results={}
   if good:
    p=forward_items(model,good,device)
    finite=all(torch.isfinite(p[k]).all().item() for k in ("pred_heatmap","pred_gazevector"))
    if finite:add_loss(tot,loss_items(p,good,device))
    heats=p["pred_heatmap"].detach().cpu().numpy();dirs=p["pred_gazevector"].detach().cpu().numpy()
    for i,heat,direction in zip(good,heats,dirs):
     raw=i["raw"];rt=raw["RT_m"];dec=bridge.decode3d(heat,direction,raw["depth_m"],
      raw["K"],raw["eye_camera_m"],raw["depth_valid"])
     xyz=dec["pred_point_camera_m"]
     world=(rt[:,:3].T@(np.asarray(xyz)-rt[:,3])).tolist() if xyz is not None else None
     norm=float(np.linalg.norm(direction))
     d=(rt[:,:3].T@(direction/norm)).tolist() if np.isfinite(direction).all() and norm>1e-12 else None
     results[i["row"]["record_id"]]=dict(predicted_world_m=world,direct_direction_world=d,
      failure_reason=dec["reason"],predicted_uv_normalized=dec["pred_uv_norm"],
      decoder_proposal_count=dec["proposal_valid_count"],
      estimated_eye_world_m=raw["eye_world_m"].tolist())
   for i in items:
    row=i["row"];r={k:row.get(k) for k in GT_KEYS}
    r.update(record_id=row["record_id"],input_status="ready" if i["raw"] is not None else "failed",
     predicted_world_m=None,direct_direction_world=None,failure_reason=i["reason"])
    r.update(results.get(row["record_id"],{}));predictions.append(r)
   if progress_path and len(predictions)%256<batch:
    atomic_json(progress_path,dict(status="evaluating",completed=len(predictions),total=len(rows),seconds=time.time()-start))
 metrics.validate_manifest_keys(predictions,rows)
 result=metrics.summarize(predictions);result["supervision_loss"]=finish_loss(tot)
 result["seconds"]=time.time()-start
 return result,predictions

def selection(m):
 a=m["overall"];s=a["success_rates"];d=a["conditional_3d_error_cm"]["mean"]
 return (s["50cm"] or 0,s["25cm"] or 0,a["point_output_coverage"] or 0,-d if d is not None else -math.inf)
def save_model(path,model,epoch,config):
 tmp=path.with_name(path.name+".tmp")
 torch.save(dict(state_dict=model.state_dict(),epoch=epoch,config=config),tmp);tmp.replace(path)
def allocation():
 return {k:os.environ.get(k) for k in ("SLURM_JOB_ID","SLURM_JOB_NAME","SLURM_JOB_NODELIST","SLURM_JOB_GPUS","CUDA_VISIBLE_DEVICES")}
def official_hashes():
 return {str(p.relative_to(bridge.OFFICIAL_DIR)):bridge.sha256(p) for p in bridge.OFFICIAL_DIR.rglob("*.py")}

def verify_protocol():
 path=OUT/"protocol.json"
 if not path.exists():raise RuntimeError("Freeze protocol before scientific runs")
 obj=json.loads(path.read_text())
 if obj["sources"]!=source_hashes():raise RuntimeError("Source differs from frozen protocol")
 if obj["official_sources"]!=official_hashes():raise RuntimeError("Official source differs from pinned snapshot")
 if obj["data_manifest_sha256"]!=bridge.sha256(OUT/"data_manifest.json"):raise RuntimeError("Data manifest changed")
 for key,value in obj["manifests"].items():
  if bridge.sha256(OUT/"data"/(key+".jsonl"))!=value:raise RuntimeError("Frozen split changed: "+key)
 for shard in range(4):
  d=json.loads((OUT/f"data_prepare_s448_shard{shard:03}.json").read_text())
  if d["status"]!="complete" or d["source_sha256"]!=bridge.sha256(Path(data.__file__)):raise RuntimeError("Data shard incomplete or stale")
 if obj["checkpoint_sha256"]!=bridge.sha256(bridge.DEFAULT_CHECKPOINT):raise RuntimeError("GFIE checkpoint changed")
 for name,digest in obj["retraining_provenance"].items():
  if bridge.sha256(bridge.DEFAULT_CHECKPOINT.parent/name)!=digest:raise RuntimeError("Pretraining provenance changed")
 if bridge.sha256(OUT/"data_prepared.json")!=obj["data_prepared_sha256"]:raise RuntimeError("Prepared data audit changed")
 return bridge.sha256(path)

def train(args):
 ph=verify_protocol();seed_all(args.seed)
 dest=OUT/"runs"/args.fold/f"seed{args.seed}";dest.mkdir(parents=True,exist_ok=True)
 if (dest/"run.json").exists() and json.loads((dest/"run.json").read_text()).get("status")=="complete":return
 if (dest/"history.json").exists():raise RuntimeError("Existing partial run: explicit audited resume is required")
 model=bridge.build_model(device=args.device)
 config=dict(policy=POLICY,fold=args.fold,seed=args.seed,protocol_sha256=ph,
  pretrained_checkpoint_sha256=model.gfie_checkpoint_sha256,batch_size=args.batch,workers=args.workers)
 atomic_json(dest/"config.json",config);atomic_json(dest/"allocation.json",allocation())
 tr=frozen_rows(args.fold,"train");va=frozen_rows(args.fold,"val")
 opt=torch.optim.Adam(model.parameters(),lr=1e-4,weight_decay=1e-4)
 best_key=None;best_dist=math.inf;best_loss=math.inf;history=[];start=time.time()
 for ep in range(21):
  trtot=collections.defaultdict(float);failures=collections.Counter();t0=time.time()
  if ep:
   model.train()
   for items in loader(tr,True,args.seed,ep,args.batch,args.workers):
    for i in items:
     if i["raw"] is None:failures[i["reason"]]+=1
    good=[i for i in items if i["raw"] is not None and (i["hv"] or i["dv"])]
    if not good:continue
    opt.zero_grad(set_to_none=True);p=forward_items(model,good,args.device);l=loss_items(p,good,args.device)
    if not torch.isfinite(l["loss"]):raise FloatingPointError("nonfinite training loss")
    l["loss"].backward()
    if any(x.grad is not None and not torch.isfinite(x.grad).all() for x in model.parameters()):
     raise FloatingPointError("nonfinite gradient")
    opt.step();add_loss(trtot,l)
  val,preds=evaluate(model,va,args.device,args.batch,args.workers,dest/"progress.json")
  if any(r["failure_reason"] in ("nonfinite_or_invalid_heatmap","invalid_network_direction") for r in preds):
   raise FloatingPointError("Model nonfinite output cannot improve checkpoint selection")
  key=selection(val);dist=val["overall"]["conditional_3d_error_cm"]["mean"]
  vloss=val["supervision_loss"]["loss"]
  selected=best_key is None or key>best_key
  if selected:
   best_key=key;save_model(dest/"best_success.pt",model,ep,config)
   atomic_json(dest/"best_validation_metrics.json",val);jsonl(dest/"best_validation_predictions.jsonl",preds)
  if dist is not None and dist<best_dist:best_dist=dist;save_model(dest/"best_3d.pt",model,ep,config)
  if vloss<best_loss:best_loss=vloss;save_model(dest/"best_loss.pt",model,ep,config)
  history.append(dict(epoch=ep,train=finish_loss(trtot) if ep else None,
   train_input_failures=dict(failures),val=val,selected_primary=selected,seconds=time.time()-t0))
  atomic_json(dest/"history.json",history)
  tmp=dest/"last.pt.tmp"
  torch.save(dict(state_dict=model.state_dict(),epoch=ep,optimizer=opt.state_dict(),
   rng_python=random.getstate(),rng_numpy=np.random.get_state(),rng_torch=torch.get_rng_state(),
   rng_cuda=torch.cuda.get_rng_state_all(),config=config),tmp);tmp.replace(dest/"last.pt")
  atomic_json(dest/"run.json",dict(status="training",epoch=ep,total_epochs=20,seconds=time.time()-start,updated_utc=utc()))
  print("EPOCH",args.fold,args.seed,ep,"success50",key[0],"success25",key[1],"coverage",key[2],"3d_cm",dist,flush=True)
 del opt,model
 if args.device.startswith("cuda"):torch.cuda.empty_cache()
 model=bridge.build_model(dest/"best_success.pt",device=args.device)
 test,preds=evaluate(model,frozen_rows(args.fold,"test"),args.device,args.batch,args.workers,dest/"progress.json")
 test["checkpoint_epoch"]=model.gfie_checkpoint_epoch
 atomic_json(dest/"evaluation/metrics.json",test);jsonl(dest/"evaluation/predictions.jsonl",preds)
 atomic_json(dest/"run.json",dict(status="complete",checkpoint_epoch=model.gfie_checkpoint_epoch,
  completed_epochs=20,seconds=time.time()-start,finished_utc=utc()))

def zero(args):
 ph=verify_protocol();model=bridge.build_model(device=args.device)
 dest=OUT/"zero_shot"/args.fold;dest.mkdir(parents=True,exist_ok=True)
 atomic_json(dest/"allocation.json",allocation())
 result,preds=evaluate(model,frozen_rows(args.fold,"test"),args.device,args.batch,args.workers,dest/"progress.json")
 result.update(protocol_sha256=ph,source_checkpoint_sha256=model.gfie_checkpoint_sha256)
 atomic_json(dest/"metrics.json",result);jsonl(dest/"predictions.jsonl",preds)
 atomic_json(dest/"run.json",dict(status="complete",finished_utc=utc()))

def smoke(args):
 import sys
 sys.path.insert(0,str(bridge.OFFICIAL_DIR))
 from gfiemodel.gfienet import GFIENet
 seed_all(42);model=GFIENet(pretrained=False).to(args.device)
 rows=[]
 for fold in data.FOLDS:
  rows+=frozen_rows(fold,"val")[:24]
 ds=Views(rows)
 items=[]
 for i in range(len(ds)):
  item=ds[i]
  if item["raw"] is not None and (item["hv"] or item["dv"]):items.append(item)
  if len(items)==2:break
 assert len(items)==2
 model.train();p=forward_items(model,items,args.device);l=loss_items(p,items,args.device)
 assert torch.isfinite(l["loss"]);l["loss"].backward()
 assert all(torch.isfinite(p[k]).all() for k in ("pred_heatmap","pred_gazevector"))
 result,preds=evaluate(model,[i["row"] for i in items],args.device,batch=2,workers=0)
 atomic_json(OUT/"runner_cpu_smoke.json",dict(status="passed",scientific_result=False,
  note="random architecture software smoke only; no official weights available or replaced",
  forward_shapes={k:list(p[k].shape) for k in ("pred_heatmap","pred_gazevector")},
  loss=float(l["loss"].detach()),manifest_records=len(preds),source_hashes=source_hashes()))
 print("SOFTWARE_SMOKE_PASSED",flush=True)

def freeze(args):
 if not bridge.DEFAULT_CHECKPOINT.exists():raise RuntimeError("Reproduced GFIE checkpoint unavailable; cannot freeze launchable protocol")
 marker_path=bridge.DEFAULT_CHECKPOINT.parent/"completed.json"
 marker=json.loads(marker_path.read_text())
 if marker["status"]!="complete" or marker["completed_epochs"]!=20:raise RuntimeError("GFIE pretraining incomplete")
 if marker["checkpoint_sha256"]!=bridge.sha256(bridge.DEFAULT_CHECKPOINT):raise RuntimeError("Published checkpoint mismatch")
 if marker["model_provenance_sha256"]!=bridge.sha256(bridge.DEFAULT_CHECKPOINT.parent/"model_provenance.json"):raise RuntimeError("Published provenance mismatch")
 if not (OUT/"data_prepared.json").exists():raise RuntimeError("Independent prepared data audit absent")
 bridge.build_model(device="cpu")
 obj=dict(policy=POLICY,sources=source_hashes(),official_sources=official_hashes(),
  data_prepared_sha256=bridge.sha256(OUT/"data_prepared.json"),
  retraining_provenance={n:bridge.sha256(bridge.DEFAULT_CHECKPOINT.parent/n) for n in ("completed.json","model_provenance.json")},
  checkpoint_sha256=bridge.sha256(bridge.DEFAULT_CHECKPOINT),
  data_manifest_sha256=bridge.sha256(OUT/"data_manifest.json"),
  manifests={f+"/"+s:bridge.sha256(OUT/"data"/f/(s+".jsonl")) for f in data.FOLDS for s in data.SPLITS})
 p=OUT/"protocol.json"
 if p.exists() and json.loads(p.read_text())!=obj:raise RuntimeError("Existing frozen protocol differs")
 atomic_json(p,obj)

def preflight(args):
 verify_protocol();model=bridge.build_model(device=args.device);seed_all(42)
 ds=Views(frozen_rows("Commons","train"))
 good=[]
 for i in range(len(ds)):
  item=ds[i]
  if item["raw"] is not None and (item["hv"] or item["dv"]):good.append(item)
  if len(good)==args.batch:break
 assert len(good)==args.batch
 model.train();out=forward_items(model,good,args.device);loss=loss_items(out,good,args.device)
 loss["loss"].backward()
 assert torch.isfinite(loss["loss"]) and all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
 for i in good[:2]:
  assert not set(GT_KEYS[3:])&set(i["x"])
 atomic_json(OUT/"gpu_preflight.json",dict(status="passed",scientific_result=False,
  batch=args.batch,allocation=allocation(),checkpoint_sha256=model.gfie_checkpoint_sha256,
  peak_cuda_memory_bytes=torch.cuda.max_memory_allocated() if args.device.startswith("cuda") else None))
 print("GPU_PREFLIGHT_PASSED",flush=True)


def aggregate(args):
 manifest=[r for f in data.FOLDS for r in frozen_rows(f,"test")]
 groups={}
 for label,paths in [("zero_shot",[OUT/"zero_shot"/f/"predictions.jsonl" for f in data.FOLDS])]+[
  (f"finetune_seed{seed}",[OUT/"runs"/f/f"seed{seed}"/"evaluation/predictions.jsonl" for f in data.FOLDS]) for seed in (42,43)]:
  rows=[json.loads(l) for p in paths for l in p.read_text().splitlines()]
  metrics.validate_manifest_keys(rows,manifest)
  groups[label]=metrics.summarize(rows)
 obj=dict(status="complete",groups=groups,protocol_sha256=verify_protocol(),created_utc=utc(),
  aggregation="pooled independent image records, not per-time averaging; per-scene results attached")
 atomic_json(OUT/"summary.json",obj)
 lines=["# GFIE → MVGT 四折结果","","官方 GFIE 架构在 GFIE 全量数据自行重训；初始化差异详见协议。",
  "单图模型使用共享六视角 Pi3X 几何与估计眼点。每张图等权，输入/输出失败计入成功率分母。","",
  "| 设置 | 3D条件均值 cm | 3D条件中位 cm | 25cm成功率 | 50cm成功率 | 输出覆盖率 | 固定3D分母 |",
  "|---|---:|---:|---:|---:|---:|---:|"]
 for name,res in groups.items():
  a=res["overall"];e=a["conditional_3d_error_cm"];s=a["success_rates"]
  lines.append(f"| {name} | {e['mean']} | {e['median']} | {s['25cm']} | {s['50cm']} | {a['point_output_coverage']} | {a['n_gt_evaluable']} |")
 (OUT/"report.md").write_text("\n".join(lines)+"\n")

if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("mode",choices=["train","zero","cpu-smoke","freeze","preflight","aggregate"])
 p.add_argument("--fold",choices=data.FOLDS);p.add_argument("--seed",type=int,choices=[42,43],default=42)
 p.add_argument("--device",default="cuda");p.add_argument("--batch",type=int,default=32);p.add_argument("--workers",type=int,default=2)
 a=p.parse_args();torch.set_num_threads(2)
 import cv2
 cv2.setNumThreads(1)
 if a.mode in ("train","zero") and not a.fold:p.error("--fold required")
 {"train":train,"zero":zero,"cpu-smoke":smoke,"freeze":freeze,"preflight":preflight,"aggregate":aggregate}[a.mode](a)
