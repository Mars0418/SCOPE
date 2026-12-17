"""Same optimizer, initialization, loss, ordering, validation selection and early stop as the lambda sweep."""
import argparse,fcntl,time,random,traceback
import numpy as np,torch
from cvgte.training import seed_everything
from cvgte.w_series import state_hash
from experiments.c0400_lossweight_v1.common import make_loss,make_run_epoch
from .common import *
from . import data
from .model import build
from .evaluate import evaluate

def save(p,obj):
 p=Path(p);tmp=p.with_suffix(p.suffix+'.tmp');torch.save(obj,tmp);tmp.replace(p)
def preflight(cfg,device='cuda'):
 td=data.Dataset(cfg,'train');ids=td.usable_indices()[:8]
 assert len(ids)>0
 x,y,sids=td.batch(ids,device);model,args=build(cfg.spec,cfg.seed);model=model.to(device)
 loss=make_loss(1. if cfg.dataset=='MVGT' else 0.)
 with torch.no_grad():before=float(loss(model(x),y,x,10.)[0])
 opt=torch.optim.Adam(model.parameters(),lr=1e-4)
 for _ in range(8):
  opt.zero_grad(set_to_none=True);p=model(x);v,_=loss(p,y,x,10.);assert torch.isfinite(v);v.backward()
  assert all(q.grad is None or torch.isfinite(q.grad).all() for q in model.parameters());opt.step()
 with torch.no_grad():after=float(loss(model(x),y,x,10.)[0])
 assert after<before,(before,after,cfg)
 del model,opt,x,y;torch.cuda.empty_cache()
 return dict(status='passed',device=device,before=before,after=after,sample_ids=sids,protocol_sha256=sha(OUT/'protocol.json'),utc=now())

def main(cfg):
 verify_sources();data.verify_inputs(cfg);torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS','4')))
 cfg.run.mkdir(parents=True,exist_ok=True)
 with (cfg.run/'task.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  if (cfg.run/'result.json').exists():print('ALREADY_COMPLETE',cfg);return
  write(cfg.run/'preflight.json',preflight(cfg))
  tr,va=[data.Dataset(cfg,s) for s in ['train','val']];ti,vi=tr.usable_indices(),va.usable_indices()
  assert len(ti) and len(vi)
  model,args=build(cfg.spec,cfg.seed);initial_hash=state_hash(model)
  seed_everything(cfg.seed);model=model.cuda();opt=torch.optim.Adam(model.parameters(),lr=1e-4)
  loss=make_loss(1. if cfg.dataset=='MVGT' else 0.);run_epoch=make_run_epoch(loss,1. if cfg.dataset=='MVGT' else 0.)
  ph=sha(OUT/'protocol.json');maxep=100 if cfg.dataset=='MVGT' else 60
  config=dict(dataset=cfg.dataset,fold=cfg.fold,variant=cfg.variant,seed=cfg.seed,factors=cfg.spec,
      initial_state_sha256=initial_hash,model_arguments=args,protocol_sha256=ph,optimizer='Adam lr1e-4 batch8',
      max_epochs=maxep,patience=10,selection='min validation global-mean 3D and min validation total loss; AND patience',
      input_eye='headbox estimated' if cfg.dataset=='MVGT' else 'GFIE annotation',
      evaluation_eye='dataset triangulated reference E_ref' if cfg.dataset=='MVGT' else 'GFIE annotation')
  write(cfg.run/'config.json',config)
  hist=[];best3=bestl=float('inf');bestl_ep=0;bad=0;first=1;previous_seconds=0.
  last=cfg.run/'last.pt'
  if last.exists():
   c=torch.load(last,map_location='cpu',weights_only=False)
   assert c['protocol_sha256']==ph and c['initial_state_sha256']==initial_hash
   model.load_state_dict(c['state_dict']);opt.load_state_dict(c['optimizer'])
   first=c['epoch']+1;hist=c['history'];best3=c['best3'];bestl=c['bestl'];bestl_ep=c['bestl_ep'];bad=c['bad'];previous_seconds=c['elapsed_seconds']
   torch.set_rng_state(c['rng_cpu']);torch.cuda.set_rng_state_all(c['rng_cuda'])
   np.random.set_state(c['rng_numpy']);random.setstate(c['rng_python'])
  start=time.time()
  if first==1:
   with torch.no_grad():v0=run_epoch(model,va,vi)
   write(cfg.run/'initial_validation.json',dict(epoch=0,val=v0))
  for ep in range(first,maxep+1):
   if bad>=10 and ep-1-bestl_ep>=10:break
   full=np.random.default_rng(cfg.seed+ep).permutation(len(tr.rows));order=full[np.isin(full,ti)]
   torch.cuda.synchronize();t0=time.time();training=run_epoch(model,tr,order,opt)
   torch.cuda.synchronize();t1=time.time()
   with torch.no_grad():validation=run_epoch(model,va,vi)
   torch.cuda.synchronize();t2=time.time();elapsed=previous_seconds+t2-start
   row=dict(epoch=ep,train=training,val=validation,train_seconds=t1-t0,val_seconds=t2-t1,seconds=elapsed,
       full_order_sha256=hashlib.sha256('\n'.join(tr.rows[i]['sample_id'] for i in full).encode()).hexdigest())
   hist.append(row)
   info=dict(state_dict=model.state_dict(),epoch=ep,model_arguments=args,seed=cfg.seed,variant=cfg.variant,
       protocol_sha256=ph,initial_state_sha256=initial_hash,val_loss=validation['loss'],val_distance_3d_cm=validation['distance_3d_cm'])
   if validation['distance_3d_cm']<best3:
    best3=validation['distance_3d_cm'];bad=0;save(cfg.run/'best_3d.pt',info)
   else:bad+=1
   if validation['loss']<bestl:
    bestl=validation['loss'];bestl_ep=ep;save(cfg.run/'best_loss.pt',info)
   save(last,dict(info,optimizer=opt.state_dict(),history=hist,best3=best3,bestl=bestl,bestl_ep=bestl_ep,bad=bad,elapsed_seconds=elapsed,
       rng_cpu=torch.get_rng_state(),rng_cuda=torch.cuda.get_rng_state_all(),rng_numpy=np.random.get_state(),rng_python=random.getstate()))
   write(cfg.run/'history.json',hist);write(cfg.run/'progress.json',dict(status='training',epoch=ep,best3=best3,bestl=bestl,bad=bad,elapsed_seconds=elapsed))
   print('EPOCH',cfg.dataset,cfg.fold,cfg.variant,cfg.seed,json.dumps(row),flush=True)
  del model,opt;torch.cuda.empty_cache()
  selections={s:evaluate(cfg,s) for s in ['best_3d','best_loss']}
  for s,k in [('best_3d','distance_3d_cm'),('best_loss','loss')]:
   assert selections[s]['epoch']==min(hist,key=lambda h:h['val'][k])['epoch']
  write(cfg.run/'result.json',dict(status='complete',config=config,selections=selections,epochs=hist[-1]['epoch'],
      train_seconds=previous_seconds+time.time()-start,protocol_sha256=ph,utc=now()))
  write(cfg.run/'progress.json',dict(status='complete',epoch=hist[-1]['epoch'],utc=now()))
  print('ABLATION_COMPLETE',cfg,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();add_args(p);cfg=parse_config(p.parse_args())
 try:main(cfg)
 except BaseException as e:
  write(cfg.run/'failure.json',dict(error=repr(e),traceback=traceback.format_exc(),utc=now(),jobid=os.environ.get('SLURM_JOB_ID')))
  raise
