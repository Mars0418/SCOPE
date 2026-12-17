"""Resumable full-data two-stage training; test is evaluated only after val selection."""
import argparse,json,time,signal,random,os,fcntl,math
from pathlib import Path
import numpy as np
import torch
from .config import ModelConfig,LossConfig
from .model import PersonCandidateModel
from .loss import direction_pretrain_loss,angular_degrees,joint_loss,decode,LossMeter
from .workflow import person_sha256
from .production_data import *
STOP=False

def stopped(*_):
 global STOP;STOP=True

def torch_save(path,value):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+'.tmp');torch.save(value,tmp);tmp.replace(path)

def summary(values):
 a=np.asarray(values,float);a=a[np.isfinite(a)]
 return dict(mean=float(a.mean()),median=float(np.median(a)),p90=float(np.percentile(a,90)),n=len(a)) if len(a) else dict(mean=None,median=None,p90=None,n=0)

def batches(values,size):
 for start in range(0,len(values),size):yield values[start:start+size]

@torch.no_grad()
def evaluate(model,values,dataset,fold,seed,stage,device,batch_size,save_predictions=None):
 total_values=len(values);unavailable=[dict(sample_id=r['sample_id'],reason=input_reason(r,dataset)) for r in values if input_reason(r,dataset)];values=[r for r in values if not input_reason(r,dataset)]
 model.eval();angle=[];loss_sum=0.;nloss=0;meter=LossMeter();methods={n:dict(distance=[],angle=[]) for n in ['global_mean','argmax','local_mean']};initial=[];preds=[];ids=[];probs=[];gtio=[];abstain=[]
 for chosen in batches(values,batch_size):
  if stage=='initial':c,y=person_batch(chosen,dataset,device);_,d=model.predict_initial(c)
  else:
   good=[]
   for row in chosen:
    with np.load(candidate_path(dataset,fold,seed,row['sample_id'])) as z:ok=str(z['status'])=='ready'
    if ok:good.append(row)
    else:abstain.append(row['sample_id'])
   if not good:continue
   chosen=good;c,y=refine_batch(chosen,dataset,fold,seed,device);out=model(c);d=out['initial_direction']
   _,detail=joint_loss(out,y,c);meter.add(detail)
   for name in methods:
    pt=decode(out,c,name);valid=y['target_valid'].bool() & torch.isfinite(y['target_xyz_cm']).all(-1)
    methods[name]['distance'].extend(torch.linalg.vector_norm(pt-y['target_xyz_cm'],dim=-1)[valid].cpu().tolist())
    a=angular_degrees(pt-c['eye_xyz_cm'],y['target_xyz_cm']-c['eye_xyz_cm'])
    methods[name]['angle'].extend(a[valid].cpu().tolist())
   iv=y['inout_valid'].bool() & c['view_mask'].bool();probs.extend(out['inout_probability'][iv].cpu().tolist());gtio.extend(y['inout'][iv].cpu().tolist())
  val,n=direction_pretrain_loss(d,y,c['eye_xyz_cm']);loss_sum+=float(val)*n;nloss+=n
  valid=y['target_valid'].bool() & torch.isfinite(y['target_xyz_cm']).all(-1) & (torch.linalg.vector_norm(y['target_xyz_cm']-c['eye_xyz_cm'],dim=-1)>1e-6)
  angle.extend(angular_degrees(d,y['target_xyz_cm']-c['eye_xyz_cm'])[valid].cpu().tolist())
  ids.extend(r['sample_id'] for r in chosen);preds.extend(d.cpu().numpy())
 result=dict(samples_total=total_values,input_unavailable=unavailable,input_available=len(values),angle_deg=summary(angle),loss_radians=loss_sum/nloss if nloss else None,valid_direction_samples=nloss,abstentions=abstain)
 if stage!='initial':
  result.update(loss=meter.result(),decoders={k:dict(distance_3d_cm=summary(v['distance']),angle_deg=summary(v['angle'])) for k,v in methods.items()})
  if len(set(gtio))>1:
   from sklearn.metrics import average_precision_score
   result['inout_ap']=float(average_precision_score(gtio,probs))
  else:result['inout_ap']=None
  result['inout_views']=len(gtio)
 if save_predictions is not None:save_npz(save_predictions,sample_ids=np.array(ids),direction=np.asarray(preds,np.float32))
 return result

def plot_history(history,destination,stage):
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 xs=[r['epoch'] for r in history];fig,axes=plt.subplots(1,2,figsize=(11,4))
 axes[0].plot(xs,[r['train_loss'] for r in history],label='train')
 axes[0].plot(xs,[r['validation_loss'] for r in history],label='validation')
 axes[0].set(xlabel='Epoch',ylabel='Angular loss (radians)' if stage=='initial' else 'Total loss');axes[0].legend()
 axes[1].plot(xs,[r['validation_angle_deg'] for r in history]);axes[1].set(xlabel='Epoch',ylabel='Validation angle (degrees)')
 for ax in axes:ax.grid(alpha=.25)
 fig.tight_layout();fig.savefig(destination,dpi=180);plt.close(fig)

def run(args):
 global STOP
 torch.set_num_threads(2);random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
 if torch.cuda.is_available():torch.cuda.manual_seed_all(args.seed)
 for sig in [signal.SIGTERM,signal.SIGUSR1,signal.SIGINT]:signal.signal(sig,stopped)
 stage=args.stage;folder=stage_dir(args.dataset,args.fold,args.seed,stage);folder.mkdir(parents=True,exist_ok=True)
 lock=(folder/'run.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 if (folder/'completed.json').exists():print('ALREADY_COMPLETE',folder,flush=True);return
 values=rows(args.dataset,args.fold);tr=[r for r in values if r['split']=='train' and not input_reason(r,args.dataset)];va=[r for r in values if r['split']=='val'];te=[r for r in values if r['split']=='test']
 excluded=[]
 if stage=='refine':
  if not (stage_dir(args.dataset,args.fold,args.seed,'candidates')/'completed.json').exists():raise RuntimeError('Full candidate preparation incomplete')
  good=[]
  for r in tr:
   with np.load(candidate_path(args.dataset,args.fold,args.seed,r['sample_id'])) as z:ok=str(z['status'])=='ready'
   if ok:good.append(r)
   else:excluded.append(r['sample_id'])
  tr=good
 if not tr or not va or not te:raise ValueError('Empty split')
 model=PersonCandidateModel().to(args.device)
 if stage=='refine':
  ck=torch.load(stage_dir(args.dataset,args.fold,args.seed,'initial')/'best_angle.pt',map_location=args.device,weights_only=False)
  model.load_state_dict(ck['state_dict']);model.freeze_initial()
  receipt=json.loads((stage_dir(args.dataset,args.fold,args.seed,'candidates')/'completed.json').read_text())
  if receipt['person_state_sha256']!=person_sha256(model):raise ValueError('Candidate initial checkpoint mismatch')
 parameters=list(model.person.parameters()) if stage=='initial' else [p for p in model.parameters() if p.requires_grad]
 optimizer=torch.optim.Adam(parameters,lr=args.lr)
 epoch=1;position=0;history=[];best_angle=best_loss=float('inf');bad=0;sum_loss=0.;sum_n=0;meter=LossMeter()
 manifest_sha=sha(rows_path(args.dataset,args.fold));last=folder/'last.pt';elapsed=0.
 if last.exists():
  ck=torch.load(last,map_location=args.device,weights_only=False)
  if ck['manifest_sha256']!=manifest_sha or ck['stage']!=stage:raise ValueError('Resume protocol mismatch')
  model.load_state_dict(ck['state_dict']);optimizer.load_state_dict(ck['optimizer'])
  epoch=ck['epoch'];position=ck['position'];history=ck['history'];best_angle=ck['best_angle'];best_loss=ck['best_loss'];bad=ck['bad'];sum_loss=ck['sum_loss'];sum_n=ck['sum_n'];meter=ck['meter'];elapsed=ck['elapsed']
  torch.set_rng_state(ck['torch_rng'].cpu());np.random.set_state(ck['numpy_rng']);random.setstate(ck['python_rng'])
  if torch.cuda.is_available() and ck.get('cuda_rng') is not None:torch.cuda.set_rng_state_all([t.cpu() for t in ck['cuda_rng']])
 started=time.time()
 def checkpoint():
  return dict(state_dict=model.state_dict(),optimizer=optimizer.state_dict(),config=model.config.to_dict(),loss_config=vars(LossConfig()),stage=stage,
    manifest_sha256=manifest_sha,epoch=epoch,position=position,history=history,best_angle=best_angle,best_loss=best_loss,bad=bad,sum_loss=sum_loss,sum_n=sum_n,meter=meter,
    elapsed=elapsed+time.time()-started,torch_rng=torch.get_rng_state(),numpy_rng=np.random.get_state(),python_rng=random.getstate(),cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
 while epoch<=args.epochs and bad<args.patience:
  model.train();order=np.random.default_rng(args.seed+epoch).permutation(len(tr));epoch_start=time.time()
  for offset in range(position,len(order),args.batch_size):
   selected=[tr[int(i)] for i in order[offset:offset+args.batch_size]]
   if stage=='initial':
    c,y=person_batch(selected,args.dataset,args.device);_,d=model.predict_initial(c);loss,n=direction_pretrain_loss(d,y,c['eye_xyz_cm'])
   else:
    c,y=refine_batch(selected,args.dataset,args.fold,args.seed,args.device);out=model(c);loss,detail=joint_loss(out,y,c);n=detail['supervised_samples'];meter.add(detail)
   if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
   optimizer.zero_grad(set_to_none=True)
   if n:
    loss.backward();torch.nn.utils.clip_grad_norm_(parameters,5.,error_if_nonfinite=True);optimizer.step()
   sum_loss+=float(loss.detach())*n;sum_n+=n;position=min(offset+args.batch_size,len(order))
   if (offset//args.batch_size)%100==0 or STOP:
    torch_save(last,checkpoint());save_json(folder/'progress.json',dict(stage=stage,epoch=epoch,processed=position,train_samples=len(tr),elapsed_seconds=elapsed+time.time()-started,job=os.environ.get('SLURM_JOB_ID')))
   if STOP:
    print('CHECKPOINTED_STOP',folder,flush=True);raise SystemExit(75)
  validation=evaluate(model,va,args.dataset,args.fold,args.seed,stage,args.device,args.batch_size)
  vloss=validation['loss_radians'] if stage=='initial' else validation['loss']['total']
  angle=validation['angle_deg']['mean'] if stage=='initial' else validation['decoders']['global_mean']['angle_deg']['mean']
  if vloss is None or angle is None or not np.isfinite([vloss,angle]).all():raise RuntimeError('No valid validation metric')
  row=dict(epoch=epoch,train_loss=sum_loss/sum_n if stage=='initial' else meter.result()['total'],validation_loss=vloss,validation_angle_deg=angle,validation=validation,epoch_seconds=time.time()-epoch_start,elapsed_seconds=elapsed+time.time()-started)
  history.append(row);print('EPOCH',json.dumps(row),flush=True)
  improved=False
  if angle<best_angle:
   best_angle=angle;improved=True;torch_save(folder/'best_angle.pt',dict(state_dict=model.state_dict(),config=model.config.to_dict(),epoch=epoch,selection='best_angle',validation=validation,manifest_sha256=manifest_sha))
  if vloss<best_loss:
   best_loss=vloss;improved=True;torch_save(folder/'best_loss.pt',dict(state_dict=model.state_dict(),config=model.config.to_dict(),epoch=epoch,selection='best_loss',validation=validation,manifest_sha256=manifest_sha))
  bad=0 if improved else bad+1;epoch+=1;position=0;sum_loss=0.;sum_n=0;meter=LossMeter()
  save_json(folder/'history.json',history);plot_history(history,folder/'loss_curve.png',stage);torch_save(last,checkpoint())
 results={}
 for selection in ['best_angle','best_loss']:
  ck=torch.load(folder/(selection+'.pt'),map_location=args.device,weights_only=False);model.load_state_dict(ck['state_dict'])
  results[selection]=dict(epoch=ck['epoch'],validation=ck['validation'],test=evaluate(model,te,args.dataset,args.fold,args.seed,stage,args.device,args.batch_size))
 if stage=='initial':
  ck=torch.load(folder/'best_angle.pt',map_location=args.device,weights_only=False);model.load_state_dict(ck['state_dict'])
  for split,part in [('train',tr),('val',va),('test',te)]:
   stats=evaluate(model,part,args.dataset,args.fold,args.seed,stage,args.device,args.batch_size,folder/('predictions_'+split+'.npz'))
   save_json(folder/('metrics_'+split+'.json'),stats)
  person_hash=person_sha256(model)
 else:person_hash=person_sha256(model)
 report=dict(status='complete',dataset=args.dataset,fold=args.fold,seed=args.seed,stage=stage,results=results,epochs=len(history),
    full_manifest_counts={s:sum(r['split']==s for r in values) for s in ['train','val','test']},input_unavailable=[dict(sample_id=r['sample_id'],split=r['split'],reason=input_reason(r,args.dataset)) for r in values if input_reason(r,args.dataset)],empty_candidates_excluded_train=excluded,
    person_state_sha256=person_hash,manifest_sha256=manifest_sha,seconds=elapsed+time.time()-started,curve=str(folder/'loss_curve.png'),
    angle_eye='same eye as model input',loss_angle_unit='radian',checkpoint_selection=['best_angle','best_loss'],test_used_for_selection=False)
 save_json(folder/'completed.json',report);print('COMPLETE',json.dumps(report),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--dataset',choices=['MVGT','GFIE','EgoBody'],required=True);p.add_argument('--fold',required=True);p.add_argument('--seed',type=int,required=True)
 p.add_argument('--stage',choices=['initial','refine'],required=True);p.add_argument('--device',default='cuda');p.add_argument('--epochs',type=int,required=True);p.add_argument('--patience',type=int,required=True);p.add_argument('--batch-size',type=int,required=True);p.add_argument('--lr',type=float,required=True)
 run(p.parse_args())
