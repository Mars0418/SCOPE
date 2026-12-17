"""Resumable sharded preparation; preserves every input row and explicit abstentions."""
import argparse,json,time,os,shutil,fcntl
from pathlib import Path
import numpy as np
import torch
from .production_data import *
from .sampling import fit_ray_sigma,select_r5,r5_visible_pool
from .model import project,sample,valid_rgb
from .config import ModelConfig

def space_guard():
 free=shutil.disk_usage(ROOT).free
 if free<31*2**30:raise RuntimeError('Storage reserve 30GiB plus 1GiB buffer; no automatic cleanup or precision reduction')

def shard_rows(dataset,fold,shard,shards):
 with rows_path(dataset,fold).open() as f:
  for i,line in enumerate(f):
   if i%shards==shard:yield json.loads(line)

def prepare_person_shard(args):
 gat=None
 if args.dataset=='EgoBody':
  from cvgte.adapters import GaTDirection
  gat=GaTDirection(ROOT,device=args.device)
 dest=OUT/'person_inputs'/args.dataset/'shards';dest.mkdir(parents=True,exist_ok=True)
 lock=(dest/f'{args.shard}.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 n=0;unavailable=0;t=time.time()
 for row in shard_rows(args.dataset,args.fold,args.shard,args.shards):
  space_guard();reason=input_reason(row,args.dataset)
  if reason:unavailable+=1
  else:prepare_person(row,args.dataset,args.fold,gat)
  n+=1
  if n%50==0:
   record=dict(done=n,seconds=time.time()-t,last=row['sample_id']);save_json(dest/f'{args.shard}.progress.json',record);print('PERSON',json.dumps(record),flush=True)
 save_json(dest/f'{args.shard}.complete.json',dict(status='complete',samples=n,input_unavailable=unavailable,input_available=n-unavailable,shards=args.shards,manifest_sha256=sha(rows_path(args.dataset,args.fold)),seconds=time.time()-t))

def finalize_person(args):
 records=[]
 for i in range(args.shards):
  r=json.loads((OUT/'person_inputs'/args.dataset/'shards'/f'{i}.complete.json').read_text());assert r['status']=='complete' and r['shards']==args.shards;records.append(r)
 expected=sum(1 for _ in rows_path(args.dataset,args.fold).open());assert sum(r['samples'] for r in records)==expected
 save_json(OUT/'person_inputs'/args.dataset/'completed.json',dict(status='complete',samples=expected,input_available=sum(r['input_available'] for r in records),input_unavailable=sum(r['input_unavailable'] for r in records),shards=args.shards,manifest_sha256=sha(rows_path(args.dataset,args.fold))))

def candidate_setup(args):
 values=rows(args.dataset,args.fold);table={r['sample_id']:r for r in values if not input_reason(r,args.dataset)}
 for seed in [42,43]:
  initial=stage_dir(args.dataset,args.fold,seed,'initial');rec=json.loads((initial/'completed.json').read_text());assert rec['status']=='complete'
  preds={}
  for split in ['train','val','test']:
   with np.load(initial/f'predictions_{split}.npz') as z:preds.update(dict(zip(z['sample_ids'].tolist(),z['direction'])))
  assert set(preds)==set(table),'Incomplete direction predictions'
  d=[];targets=[];eyes=[]
  for r in values:
   if input_reason(r,args.dataset) or r['split']!='train' or not r['supervision']['target_valid']:continue
   with np.load(feature_path(args.dataset,r['sample_id'])) as z:e=z['eye_xyz_cm']
   target=np.asarray(r['supervision']['target_xyz_cm'])
   if not np.isfinite(target).all() or np.linalg.norm(target-e)<=1e-6:continue
   d.append(preds[r['sample_id']]);eyes.append(e);targets.append(target)
  fitted=fit_ray_sigma(d,targets,eyes,split='train')
  directory=stage_dir(args.dataset,args.fold,seed,'candidates');save_npz(directory/'directions.npz',sample_ids=np.array(list(preds)),direction=np.stack(list(preds.values())))
  save_json(directory/'setup.json',dict(status='ready',sigma=fitted,checkpoint_sha256=sha(initial/'best_angle.pt'),person_state_sha256=rec['person_state_sha256'],manifest_sha256=sha(rows_path(args.dataset,args.fold))))

def candidate_shard(args):
 dirs={};setups={}
 for seed in [42,43]:
  directory=stage_dir(args.dataset,args.fold,seed,'candidates');setups[seed]=json.loads((directory/'setup.json').read_text())
  with np.load(directory/'directions.npz') as z:dirs[seed]=dict(zip(z['sample_ids'].tolist(),z['direction']))
 dest=OUT/'candidate_shards'/args.dataset/args.fold;dest.mkdir(parents=True,exist_ok=True)
 lock=(dest/f'{args.shard}.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 done=0;empty={42:0,43:0};t=time.time()
 for row in shard_rows(args.dataset,args.fold,args.shard,args.shards):
  space_guard();sid=row['sample_id'];pending=[]
  for seed in [42,43]:
   p=candidate_path(args.dataset,args.fold,seed,sid)
   if p.exists():
    with np.load(p) as z:
     if str(z['person_state_sha256'])!=setups[seed]['person_state_sha256']:raise ValueError('Stale candidate')
     empty[seed]+=int(str(z['status'])!='ready')
   else:pending.append(seed)
  if pending and input_reason(row,args.dataset):
   for seed in pending:
    empty[seed]+=1
    save_npz(candidate_path(args.dataset,args.fold,seed,sid),status=np.array('abstain'),reason=np.array(input_reason(row,args.dataset)),sample_id=np.array(sid),query_xyz_cm=np.empty((0,3),np.float32),query_mask=np.empty(0,bool),proposal_direction_world=np.full(3,np.nan,np.float32),cached_depth_known=np.empty((6,0),bool),cached_occluded=np.empty((6,0),bool),person_state_sha256=np.array(setups[seed]['person_state_sha256']))
   pending=[]
  if pending:
   c,cloud,interval,scale=geometry_inputs(row,args.dataset,args.fold);eye=c['eye_xyz_cm'][0].numpy();visible=r5_visible_pool(cloud,eye,interval,scale)
   for seed in pending:
    result=select_r5(cloud,eye,dirs[seed][sid],interval,scale,sid,sigma_deg=setups[seed]['sigma']['sigma_deg'],direction_source_sha256=setups[seed]['checkpoint_sha256'],prepared_pool=visible)
    pts=result['query_xyz_cm'];mk=result['query_mask'];known=np.zeros((6,len(pts)),bool);occ=known.copy();status=result['provenance']['status']
    if len(pts):
     point=torch.from_numpy(pts)[None];uv,z,projected=project(point,c['K'],c['RT'],c['image_hw']);projected=valid_rgb(c,uv,projected & c['view_mask'][...,None])
     dep=c['depth_cm'].float();dv=c['depth_valid'].bool()&torch.isfinite(dep)&(dep>0)
     surf=sample(torch.where(dv,dep,torch.zeros_like(dep))[:,:,None],uv,'nearest').squeeze(-1)
     kd=projected&(sample(dv.float()[:,:,None],uv,'nearest').squeeze(-1)>.5)
     oc=kd&(z>surf+ModelConfig().depth_margin_fraction*scale);known=kd[0].numpy();occ=oc[0].numpy()
    else:empty[seed]+=1
    save_npz(candidate_path(args.dataset,args.fold,seed,sid),status=np.array(status),sample_id=np.array(sid),query_xyz_cm=pts,query_mask=mk,
      proposal_direction_world=result['proposal_direction_world'],cached_depth_known=known,cached_occluded=occ,person_state_sha256=np.array(setups[seed]['person_state_sha256']))
   del c,cloud,visible
  done+=1
  if done%20==0:
   record=dict(done=done,empty=empty,seconds=time.time()-t,last=sid);save_json(dest/f'{args.shard}.progress.json',record);print('CANDIDATES',json.dumps(record),flush=True)
 save_json(dest/f'{args.shard}.complete.json',dict(status='complete',samples=done,empty=empty,shards=args.shards,seconds=time.time()-t,manifest_sha256=sha(rows_path(args.dataset,args.fold))))

def finalize_candidates(args):
 directory=OUT/'candidate_shards'/args.dataset/args.fold;parts=[]
 for i in range(args.shards):
  r=json.loads((directory/f'{i}.complete.json').read_text());assert r['status']=='complete' and r['shards']==args.shards;parts.append(r)
 n=sum(1 for _ in rows_path(args.dataset,args.fold).open());assert sum(r['samples'] for r in parts)==n
 for seed in [42,43]:
  dest=stage_dir(args.dataset,args.fold,seed,'candidates');setup=json.loads((dest/'setup.json').read_text())
  save_json(dest/'completed.json',dict(status='complete',samples=n,empty=sum(r['empty'][str(seed)] for r in parts),person_state_sha256=setup['person_state_sha256'],manifest_sha256=setup['manifest_sha256'],sigma=setup['sigma']))

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['person','person_finalize','candidate_setup','candidates','candidate_finalize']);p.add_argument('--dataset',required=True);p.add_argument('--fold',required=True)
 p.add_argument('--shard',type=int,default=int(os.environ.get('SLURM_ARRAY_TASK_ID','0')));p.add_argument('--shards',type=int,default=1);p.add_argument('--device',default='cuda');a=p.parse_args()
 torch.set_num_threads(2)
 import cv2;cv2.setNumThreads(1)
 {'person':prepare_person_shard,'person_finalize':finalize_person,'candidate_setup':candidate_setup,'candidates':candidate_shard,'candidate_finalize':finalize_candidates}[a.stage](a)
