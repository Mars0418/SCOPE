"""Stabilised C0400 B0 training on MVGT (T0) plus training-time initial-direction perturbation (T1).
Architecture, loss (GT3D KL x10 + direction (1-cos) x10 + in/out BCE x1), candidates for val/test unchanged."""
import sys,os,json,time,math,copy,random,fcntl,traceback,numpy as np,torch
from cvgte.training import seed_everything
from cvgte import factorial_train as ft
from experiments.c0400_ablation_v1 import data
from experiments.c0400_ablation_v1.model import build
from experiments.c0400_lossweight_v1.common import make_loss,make_run_epoch
from .common import *

class PertDataset(data.Dataset):
 """B0 inputs; in training (perturb=True) each sample uses, per epoch, the original (p=0.2) or one of NCOPY perturbed copies."""
 def __init__(self,cfg,split,perturb=False):
  super().__init__(cfg,split);self.perturb=perturb and split=="train";self.epoch=0;self.used=[]
 def batch(self,indices,device):
  x,y,ids=super().batch(indices,device)
  if not self.perturb:return x,y,ids
  for j,sid in enumerate(ids):
   rng=np.random.default_rng(h("pick",self.cfg.seed,self.epoch,sid))
   if rng.random()<P_ORIGINAL:self.used.append(-1);continue
   k=int(rng.integers(NCOPY));z=data.npz(str(cache(self.cfg.fold,sid,k)))
   if not z["mask"].any():self.used.append(-2);continue
   n=x["query_mask"].shape[1];m=len(z["mask"])
   if m>n:  # grow padding for the whole batch
    x["query_xyz_m"]=torch.nn.functional.pad(x["query_xyz_m"],(0,0,0,m-n));x["query_mask"]=torch.nn.functional.pad(x["query_mask"],(0,m-n));n=m
   q=torch.zeros(n,3,device=device);q[:m]=torch.from_numpy(z["points"]).to(device);msk=torch.zeros(n,dtype=torch.bool,device=device);msk[:m]=torch.from_numpy(z["mask"]).to(device)
   x["query_xyz_m"][j]=q;x["query_mask"][j]=msk
   for key in list(data.CK)+["direction_world"]:x[key][j]=torch.from_numpy(np.asarray(z[key])).to(x[key])
   self.used.append(k)
  return x,y,ids

class Stepper:
 """AdamW + linear warmup + cosine decay; EMA updated after every step."""
 def __init__(self,model,ema,steps_per_epoch):
  self.opt=torch.optim.AdamW(model.parameters(),lr=OPT["lr"],weight_decay=OPT["weight_decay"]);self.model=model;self.ema=ema
  self.total=steps_per_epoch*OPT["max_epochs"];self.warm=steps_per_epoch*OPT["warmup_epochs"];self.t=0
 def zero_grad(self,set_to_none=True):self.opt.zero_grad(set_to_none=set_to_none)
 def lr(self):
  if self.t<self.warm:return OPT["lr"]*(self.t+1)/self.warm
  return OPT["lr"]*.5*(1+math.cos(math.pi*min(1.,(self.t-self.warm)/max(1,self.total-self.warm))))
 def step(self):
  for g in self.opt.param_groups:g["lr"]=self.lr()
  self.opt.step();self.t+=1
  with torch.no_grad():
   d=min(OPT["ema_decay"],(1+self.t)/(10+self.t))
   for e,p in zip(self.ema.state_dict().values(),self.model.state_dict().values()):
    if e.dtype.is_floating_point:e.mul_(d).add_(p.detach(),alpha=1-d)
    else:e.copy_(p)
 def state(self):return dict(opt=self.opt.state_dict(),t=self.t)
 def load(self,s):self.opt.load_state_dict(s["opt"]);self.t=s["t"]

def save(p,obj):
 p=Path(p);t=p.with_suffix(p.suffix+".tmp");torch.save(obj,t);t.replace(p)

def main(fold,variant,seed):
 cfg=base_cfg(fold,seed);run=run_dir(fold,variant,seed);run.mkdir(parents=True,exist_ok=True)
 pert=VARIANTS[variant]["perturb"]
 if pert:assert load(OUT/"inputs"/fold/"prepared.json")["status"]=="complete"
 with (run/"task.lock").open("a") as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  if (run/"result.json").exists():print("ALREADY_COMPLETE");return
  tr=PertDataset(cfg,"train",pert);va=PertDataset(cfg,"val");ti,vi=tr.usable_indices(),va.usable_indices()
  model,args=build(cfg.spec,seed);seed_everything(seed);model=model.cuda();ema=copy.deepcopy(model).eval()
  for p in ema.parameters():p.requires_grad_(False)
  st=Stepper(model,ema,math.ceil(len(ti)/8))
  loss=make_loss(1.);run_epoch=make_run_epoch(loss,1.)
  config=dict(dataset="MVGT",fold=fold,variant=variant,seed=seed,perturb=pert,ncopy=NCOPY,max_deg=MAXDEG,p_original=P_ORIGINAL,opt=OPT,
     model_arguments=args,factors=cfg.spec,input_eye="headbox estimated E_input",evaluation_eye="dataset triangulated reference E_ref")
  write(run/"config.json",config)
  hist=[];best3=bestl=float("inf");bad3=badl=0;first=1;last=run/"last.pt"
  if last.exists():
   c=torch.load(last,map_location="cpu",weights_only=False);model.load_state_dict(c["model"]);ema.load_state_dict(c["ema"]);st.load(c["stepper"])
   first=c["epoch"]+1;hist=c["history"];best3,bestl,bad3,badl=c["best3"],c["bestl"],c["bad3"],c["badl"]
   torch.set_rng_state(c["rng_cpu"]);torch.cuda.set_rng_state_all(c["rng_cuda"]);np.random.set_state(c["rng_np"]);random.setstate(c["rng_py"])
  start=time.time()
  for ep in range(first,OPT["max_epochs"]+1):
   if bad3>=OPT["patience"] and badl>=OPT["patience"]:break
   tr.epoch=ep;tr.used=[]
   full=np.random.default_rng(seed+ep).permutation(len(tr.rows));order=full[np.isin(full,ti)]
   t0=time.time();training=run_epoch(model,tr,order,st);t1=time.time()
   with torch.no_grad():validation=run_epoch(ema,va,vi)
   used={str(k):tr.used.count(k) for k in sorted(set(tr.used))}
   row=dict(epoch=ep,lr_end=st.lr(),train=training,val=validation,copies_used=used,train_seconds=t1-t0,val_seconds=time.time()-t1);hist.append(row)
   info=dict(state_dict=ema.state_dict(),epoch=ep,model_arguments=args,seed=seed,variant=variant,val_loss=validation["loss"],val_distance_3d_cm=validation["distance_3d_cm"])
   if validation["distance_3d_cm"]<best3:best3=validation["distance_3d_cm"];bad3=0;save(run/"best_3d.pt",info)
   else:bad3+=1
   if validation["loss"]<bestl:bestl=validation["loss"];badl=0;save(run/"best_loss.pt",info)
   else:badl+=1
   save(last,dict(model=model.state_dict(),ema=ema.state_dict(),stepper=st.state(),epoch=ep,history=hist,best3=best3,bestl=bestl,bad3=bad3,badl=badl,
     rng_cpu=torch.get_rng_state(),rng_cuda=torch.cuda.get_rng_state_all(),rng_np=np.random.get_state(),rng_py=random.getstate()))
   write(run/"history.json",hist);print("EPOCH",fold,variant,seed,json.dumps(dict(epoch=ep,val3d=validation["distance_3d_cm"],val_loss=validation["loss"],used=used)),flush=True)
  from .evaluate import evaluate
  sel={s:evaluate(fold,variant,seed,s) for s in ["best_3d","best_loss"]}
  write(run/"result.json",dict(status="complete",config=config,selections=sel,epochs=hist[-1]["epoch"],seconds=time.time()-start,utc=now()))
  print("COMPLETE",fold,variant,seed,flush=True)

if __name__=="__main__":
 fold,variant,seed=sys.argv[1],sys.argv[2],int(sys.argv[3])
 try:main(fold,variant,seed)
 except BaseException as e:
  write(run_dir(fold,variant,seed)/"failure.json",dict(error=repr(e),traceback=traceback.format_exc(),utc=now(),jobid=os.environ.get("SLURM_JOB_ID")));raise
