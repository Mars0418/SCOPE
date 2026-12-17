"""One GFIE seed-42 run of unchanged MVDir geometry architecture, with one real view."""
from pathlib import Path
import os,json,time,hashlib,random,sys,datetime
import numpy as np
import torch
ROOT=Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project')
OUT=ROOT/'outputs/mvdir_gfie_geo_v1/seed42'
EXP=ROOT/'src/experiments/mvdir_gfie_geo_v1'
sys.path.insert(0,str(ROOT/'src'))
from experiments.mv_direction_fusion_v1 import train as original
from experiments.gfie_c0400_v1 import common as gf
from cvgte.direction_lookat import lookat_rotation,crop_centre_ray,GAT_BASIS
SEED=42
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def atomic_json(p,x):
 p=Path(p);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n');t.replace(p)
def save_pt(p,x):
 p=Path(p);t=p.with_suffix(p.suffix+'.tmp');torch.save(x,t);t.replace(p)
def unit(v):
 v=np.asarray(v,float);return v/np.linalg.norm(v,axis=-1,keepdims=True)
def angles(a,b):
 return np.degrees(np.arccos(np.clip((unit(a)*unit(b)).sum(-1),-1,1)))
def verify():
 for rel,h in json.loads((OUT/'source_hashes.json').read_text()).items():
  assert sha(ROOT/rel)==h,'Source/input changed: '+rel
def prepare():
 dst=OUT/'geometry.npz'
 if dst.exists():
  meta=json.loads((OUT/'prepared.json').read_text());assert sha(dst)==meta['geometry_sha256'];return
 rows=json.loads((gf.BASE/'manifest.json').read_text())
 audit={x['sample_id']:x for x in map(json.loads,(ROOT/'outputs/c0400_lossweight_v1/gfie_dataeye/input_audit.jsonl').read_text().splitlines())}
 rows=[r for r in rows if audit[r['sample_id']]['usable']]
 assert len(rows)==21122 and len({r['sample_id'] for r in rows})==len(rows)
 counts={s:sum(r['split']==s for r in rows) for s in ['train','val','test']}
 assert counts=={'train':14834,'val':3143,'test':3145}
 arrays={k:[] for k in ['sid','split','scene','geo','mask','target_local','target_direction','frame','w1','eye','target']}
 max_replay=0.;t0=time.time()
 for i,r in enumerate(rows):
  sid=r['sample_id']
  with np.load(ROOT/'outputs/c0400_lossweight_v1/gfie_dataeye/inputs'/(sid.replace('/','__')+'.npz')) as c:
   eye=c['eye_xyz'].astype(float);w1=unit(c['direction_world']);scale=float(c['scene_scale_m'])
  assert np.allclose(eye,r['eye_cm'],atol=1e-3)
  with np.load(gf.feat_path(sid)) as f:raw=f['gat_raw'].astype(float)
  L=original.local_frame(w1);view=gf.view0(r)
  A=lookat_rotation(crop_centre_ray(view))@GAT_BASIS
  corrected=unit(A@unit(raw))
  delta=float(np.linalg.norm(corrected-w1));max_replay=max(max_replay,delta)
  assert delta<1e-5,(sid,delta)
  g=unit(L.T@corrected);toc=unit(L.T@(-eye));Rl=L.T@A
  x1,y1,x2,y2=r['head_bbox_xyxy'];W,H=gf.W0,gf.H0
  geo=np.zeros((6,19),np.float32)
  geo[0]=np.r_[Rl.ravel(),g,toc,[g@toc,np.log(max((x2-x1)*(y2-y1),1))/2-5,float(x1<=2 or y1<=2 or x2>=W-2 or y2>=H-2),np.log(np.linalg.norm(eye)/scale)]]
  mask=np.array([True,False,False,False,False,False])
  target=np.asarray(r['target_cm'],float)
  target_local=(L.T@unit(target-eye)).astype(np.float32)
  target_direction=unit(target-np.asarray(r['eye_cm'],float))
  values=dict(sid=sid,split=r['split'],scene=r['scene'],geo=geo,mask=mask,target_local=target_local,target_direction=target_direction,frame=L,w1=w1,eye=eye,target=target)
  for k in arrays:arrays[k].append(values[k])
  if (i+1)%2000==0:
   p=dict(stage='prepare',done=i+1,total=len(rows),seconds=time.time()-t0)
   atomic_json(OUT/'progress.json',p);print('PREPARE',json.dumps(p),flush=True)
 arrays={k:np.asarray(v) for k,v in arrays.items()}
 assert np.isfinite(arrays['geo']).all() and np.isfinite(arrays['target_local']).all()
 test=arrays['split']=='test';baseline=angles(arrays['w1'][test],arrays['target_direction'][test])
 assert abs(float(baseline.mean())-17.07970967540708)<1e-5,float(baseline.mean())
 with (OUT/'geometry.npz.tmp').open('wb') as f:np.savez(f,**arrays)
 (OUT/'geometry.npz.tmp').replace(dst)
 meta=dict(status='complete',counts=counts,geometry_sha256=sha(dst),max_direction_replay_l2=max_replay,baseline_test_angle_deg=float(baseline.mean()),real_views=1,geometry_dimension=19,seconds=time.time()-t0,
   split_ids_sha256={s:hashlib.sha256('\n'.join(arrays['sid'][arrays['split']==s].tolist()).encode()).hexdigest() for s in counts})
 atomic_json(OUT/'prepared.json',meta);print('PREPARED',json.dumps(meta),flush=True)
def stats(v):
 v=np.asarray(v,float);return dict(n=len(v),mean=float(v.mean()),median=float(np.median(v)),p90=float(np.quantile(v,.9)),below5=float((v<5).mean()),below10=float((v<10).mean()),below15=float((v<15).mean()))
def main():
 OUT.mkdir(parents=True,exist_ok=True);verify();prepare()
 if (OUT/'result.json').exists():print('ALREADY_COMPLETE');return
 torch.set_num_threads(4);torch.manual_seed(SEED);np.random.seed(SEED);random.seed(SEED)
 assert torch.cuda.is_available(),'Slurm GPU allocation required'
 a=dict(np.load(OUT/'geometry.npz',allow_pickle=False));splits={s:np.flatnonzero(a['split']==s) for s in ['train','val','test']}
 for s in splits:
  for other in splits:
   if s!=other:assert not set(a['sid'][splits[s]])&set(a['sid'][splits[other]])
 geo=torch.from_numpy(a['geo']).cuda();mask=torch.from_numpy(a['mask']).cuda();target=torch.from_numpy(a['target_local']).cuda()
 model=original.MVDir(False,False).cuda();opt=torch.optim.AdamW(model.parameters(),3e-4,weight_decay=1e-2)
 def batch(ix,drop=0.):
  b={'geo':geo[ix],'mask':mask[ix].clone()}
  if drop:
   keep=(torch.rand(b['mask'].shape,device='cuda')>drop)&b['mask'];none=keep.sum(1)==0;keep[none]=b['mask'][none];b['mask']=keep
  return b,target[ix]
 @torch.no_grad()
 def evaluate(ix):
  model.eval();b,t=batch(ix);mu,k=model(b);loss=original.nll(mu,k,t)
  assert torch.isfinite(mu).all() and torch.isfinite(k).all() and torch.isfinite(loss).all()
  md=mu.cpu().numpy();world=unit(np.einsum('nij,nj->ni',a['frame'][ix],md));err=angles(world,a['target_direction'][ix])
  out=dict(nll=float(loss.mean()),**stats(err))
  return out,world,k.cpu().numpy(),err
 model.eval()
 with torch.no_grad():
  b,t=batch(splits['train'][:64]);mu,k=model(b)
  torch.testing.assert_close(mu,torch.tensor([0.,0.,1.],device='cuda').expand_as(mu),rtol=0,atol=0)
  original_loss=original.nll(mu,k,t).mean()
 assert torch.isfinite(original_loss)
 model.train();b,t=batch(splits['train'][:64],.3);mu,k=model(b);loss=original.nll(mu,k,t).mean();loss.backward()
 assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
 # Discard preflight graph/state and reset the original seed before fitting.
 del model,opt
 torch.manual_seed(SEED);np.random.seed(SEED);random.seed(SEED)
 model=original.MVDir(False,False).cuda();opt=torch.optim.AdamW(model.parameters(),3e-4,weight_decay=1e-2)
 atomic_json(OUT/'preflight.json',dict(status='passed',initial_output_equals_gat=True,finite_loss_and_gradients=True,real_views=1,split_disjoint=True))
 history=[];best_nll=float('inf');best_angle=float('inf');bad=0;first=1;elapsed_before=0.
 if (OUT/'last.pt').exists():
  c=torch.load(OUT/'last.pt',map_location='cpu',weights_only=False);model.load_state_dict(c['state_dict']);opt.load_state_dict(c['optimizer'])
  history=c['history'];first=c['epoch']+1;best_nll=c['best_nll'];best_angle=c['best_angle'];bad=c['bad'];elapsed_before=c['elapsed_seconds']
  torch.set_rng_state(c['rng_cpu']);torch.cuda.set_rng_state_all(c['rng_cuda']);np.random.set_state(c['rng_numpy']);random.setstate(c['rng_python'])
 start=time.time()
 for ep in range(first,201):
  if bad>=20:break
  ep_start=time.time();model.train();perm=np.random.permutation(splits['train']);loss_sum=0
  for i in range(0,len(perm),64):
   ix=perm[i:i+64];b,t=batch(ix,.3);mu,k=model(b);loss=original.nll(mu,k,t).mean()
   assert torch.isfinite(loss),'Nonfinite training loss'
   opt.zero_grad();loss.backward();opt.step();loss_sum+=float(loss)*len(ix)
  val,_,_,_=evaluate(splits['val'])
  elapsed=elapsed_before+time.time()-start
  row=dict(epoch=ep,train_nll=loss_sum/len(perm),val_nll=val['nll'],val_angle_deg=val['mean'],epoch_seconds=time.time()-ep_start,elapsed_seconds=elapsed)
  info=dict(state_dict=model.state_dict(),epoch=ep,seed=SEED,variant='geo',dataset='GFIE',input_eye='dataset',val_nll=val['nll'],val_angle_deg=val['mean'])
  if val['nll']<best_nll:
   best_nll=val['nll'];bad=0;save_pt(OUT/'best_nll.pt',info)
  else:bad+=1
  if val['mean']<best_angle:
   best_angle=val['mean'];save_pt(OUT/'best_angle.pt',info)
  history.append(row);atomic_json(OUT/'history.json',history)
  save_pt(OUT/'last.pt',dict(info,optimizer=opt.state_dict(),history=history,best_nll=best_nll,best_angle=best_angle,bad=bad,elapsed_seconds=elapsed,
   rng_cpu=torch.get_rng_state(),rng_cuda=torch.cuda.get_rng_state_all(),rng_numpy=np.random.get_state(),rng_python=random.getstate()))
  atomic_json(OUT/'progress.json',dict(stage='training',max_epochs=200,bad_epochs=bad,patience=20,**row))
  print('EPOCH',json.dumps(row),flush=True)
 testix=splits['test'];baseline_err=angles(a['w1'][testix],a['target_direction'][testix]);baseline=stats(baseline_err)
 results={}
 for name in ['best_nll','best_angle']:
  ck=OUT/(name+'.pt');c=torch.load(ck,map_location='cpu',weights_only=False);model.load_state_dict(c['state_dict'])
  val,_,_,_=evaluate(splits['val']);test,world,kappa,err=evaluate(testix)
  cdf=(1-np.exp(-kappa*(1-np.cos(np.radians(err)))))/(1-np.exp(-2*kappa))
  result=dict(checkpoint=str(ck),checkpoint_sha256=sha(ck),epoch=c['epoch'],val=val,test=test,
    improvement_deg=baseline['mean']-test['mean'],improved_sample_fraction=float((err<baseline_err).mean()),cov68=float((cdf<=.68).mean()),cov95=float((cdf<=.95).mean()),
    per_scene={sc:stats(err[a['scene'][testix]==sc]) for sc in sorted(set(a['scene'][testix].tolist()))})
  results[name]=result
  with (OUT/(name+'_predictions_test.jsonl')).open('w') as f:
   for j,ix in enumerate(testix):f.write(json.dumps(dict(sample_id=str(a['sid'][ix]),baseline_angle_deg=float(baseline_err[j]),angle_deg=float(err[j]),direction_world=world[j].tolist(),kappa=float(kappa[j])))+'\n')
 verify()
 result=dict(status='complete',seed=SEED,variant='MVDir geometry, single-view GFIE adaptation',baseline=baseline,selections=results,epochs=history[-1]['epoch'],
   train_seconds=elapsed_before+time.time()-start,primary_selection='best_nll',early_stop='Original MVDir: 20 epochs without validation NLL improvement, max 200 epochs',
   notes=['One real view, five masked slots; no multi-view gain is implied.','Fresh GFIE training, not zero-shot transfer from MVGT.','Dataset annotation eye for inputs and evaluation, matching current GFIE C0400 protocol.','Direction only; no target depth, candidate selection or final 3D point prediction.','Same original MVDir model class and vMF NLL; best_angle is a secondary checkpoint from the same visited epochs.'])
 atomic_json(OUT/'result.json',result)
 lines=['# MVDir几何版：GFIE单视角，seed 42','','训练/验证/测试：14834/3143/3145；标注眼点；冻结GaT。原MVDir架构和vMF NLL，验证NLL早停。','','| 方法/选模 | 选中轮次 | 测试平均角度° | 中位角度° | 相对GaT改善° |','|---|---:|---:|---:|---:|',f"| GaT基线 | — | {baseline['mean']:.6f} | {baseline['median']:.6f} | — |"]
 for name,label in [('best_nll','验证NLL最小（主结果）'),('best_angle','验证角度最小（同一训练对照）')]:
  z=results[name];lines.append(f"| MVDir：{label} | {z['epoch']} | {z['test']['mean']:.6f} | {z['test']['median']:.6f} | {z['improvement_deg']:.6f} |")
 lines+=['','这是单视角几何校正实验，没有多视角融合收益，也未接入C0400预测3D目标点。']
 (OUT/'report.md').write_text('\n'.join(lines)+'\n')
 atomic_json(OUT/'progress.json',dict(stage='complete',epochs=history[-1]['epoch'],primary_test_angle_deg=results['best_nll']['test']['mean']))
 print('DONE',json.dumps(result,ensure_ascii=False),flush=True)
if __name__=='__main__':
 try:main()
 except BaseException as e:
  OUT.mkdir(parents=True,exist_ok=True);atomic_json(OUT/'failure.json',dict(error=repr(e),time_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()));raise
