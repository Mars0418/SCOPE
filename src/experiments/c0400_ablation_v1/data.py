"""Frozen baseline data and explicit input-only cache overlays; labels never enter input construction."""
from functools import lru_cache
import numpy as np,torch,json
from cvgte import factorial_inputs as fi,factorial_train as ft
from cvgte.training import read_jsonl
from experiments.gaze_visibility_count_v1 import inputs as old
from experiments.gfie_c0400_v1 import common as gf
from .common import *
CK=('eye_xyz','local_frame','head_uv','head_point_valid','head_valid','head_metadata')
GF_INPUT=ROOT/'outputs/c0400_lossweight_v1/gfie_dataeye'
@lru_cache(maxsize=6)
def rows(dataset,fold):
 if dataset=='MVGT':return ft.ds.rows_for(fold)
 audit={r['sample_id']:r for r in read_jsonl(GF_INPUT/'input_audit.jsonl')}
 return [r for r in load(gf.BASE/'manifest.json') if audit[r['sample_id']]['usable']]
@lru_cache(maxsize=1)
def gf_labels():return {r['sample_id']:r for s in ['train','val','test'] for r in read_jsonl(gf.BASE/f'labels_{s}.jsonl')}
@lru_cache(maxsize=16)
def audit(cfg):
 if cfg.uses_original:
  if cfg.dataset=='MVGT':return {sid:dict(usable=r['budgets'].get(str(cfg.spec['budget']),{}).get('usable',False),reason=r.get('reason')) for sid,r in old.audit_table(cfg.fold).items()}
  return {r['sample_id']:r for r in read_jsonl(GF_INPUT/'input_audit.jsonl')}
 p=load(cfg.inputs/'prepared.json');assert p['status']=='complete' and p['protocol_sha256']==sha(OUT/'protocol.json')
 assert sha(cfg.inputs/'audit.jsonl')==p['audit_sha256']
 return {r['sample_id']:r for r in read_jsonl(cfg.inputs/'audit.jsonl')}
def verify_inputs(cfg):
 if cfg.uses_original:
  if cfg.dataset=='MVGT':old.verify(cfg.fold)
  else:
   p=load(GF_INPUT/'prepared.json');assert p['usable']==21122
 else:audit(cfg)
 return True
@lru_cache(maxsize=128)
def npz(path):
 with np.load(path,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def condition(cfg,row):
 sid=row['sample_id']
 if cfg.dataset=='MVGT':c=dict(fi.cached(cfg.fold,sid))
 else:c=dict(npz(str(GF_INPUT/'inputs'/(sid.replace('/','__')+'.npz'))))
 if not cfg.uses_original:c.update(npz(str(cfg.cache(sid))))
 return c
def geometry(cfg,row):
 with np.load(row['cache_path']) as z:a={k:z[k].copy() for k in ['K','RT','image_hw','depth_m','depth_valid']}
 if cfg.variant=='M1':
  z=npz(str(OUT/'geometry_da3/cache'/(row['sample_id'].replace('/','__')+'.npz')))
  a['depth_m']=z['depth_m'];a['depth_valid']=z['depth_valid']
 return a

class Dataset:
 def __init__(self,cfg,split,labels=True,limit=None):
  self.cfg=cfg;self.spec=cfg.spec
  self.rows=[r for r in rows(cfg.dataset,cfg.fold) if r['split']==split]
  if limit:self.rows=self.rows[:limit]
  self.labels=labels
  if labels:
   assert split in ['train','val']
   self.lab=ft.supervision_labels(cfg.fold,self.rows) if cfg.dataset=='MVGT' else gf_labels()
 def usable_indices(self):
  a=audit(self.cfg)
  return np.array([i for i,r in enumerate(self.rows) if a[r['sample_id']]['usable']],np.int64)
 def batch(self,indices,device):
  chosen=[self.rows[int(i)] for i in indices];items=[];cfg=self.cfg;n=cfg.spec['budget']
  for row in chosen:
   sid=row['sample_id'];c=condition(cfg,row)
   if cfg.dataset=='MVGT':
    a=geometry(cfg,row);x=dict(a)
    sem=ft.ss.store('siglip2',sid)['semantic']
    if cfg.uses_original:
     s=old.cached(cfg.fold,sid);points,mask=s[f'points_{n}'],s[f'mask_{n}']
    else:points,mask=c['points'],c['mask']
   else:
    f=npz(str(gf.feat_path(sid)));dm=np.zeros((6,gf.RH,gf.RW),np.float32);dm[0]=c['depth0'].astype(np.float32)
    sem=np.zeros((6,)+f['semantic'].shape,np.float32);sem[0]=f['semantic']
    x=dict(K=np.repeat(gf.KR[None],6,0).astype(np.float32),RT=gf.RT6(),image_hw=np.tile([gf.RH,gf.RW],(6,1)).astype(np.float32),depth_m=dm,depth_valid=dm>0)
    points,mask=c['points'],c['mask']
   x.update({k:c[k] for k in CK})
   x.update(scene_scale_m=c['scene_scale_m'],direction_world=c['direction_world'],semantic=sem,query_xyz_m=points,query_mask=mask)
   assert mask.any();items.append(x)
  maximum=max(len(x['query_mask']) for x in items)
  for x in items:
   size=len(x['query_mask']);x['query_xyz_m']=np.pad(x['query_xyz_m'],((0,maximum-size),(0,0)))
   x['query_mask']=np.pad(x['query_mask'],(0,maximum-size),constant_values=False)
  x={k:torch.from_numpy(np.stack([a[k] for a in items])).to(device) for k in items[0]}
  y=None
  if self.labels:
   lab=[ft.label_arrays(self.lab[r['sample_id']]) for r in chosen]
   y={k:torch.from_numpy(np.stack([a[k] for a in lab])).to(device) for k in lab[0]}
  assert not {'target_xyz','uv','inout','common_localization'}&set(x)
  return x,y,[r['sample_id'] for r in chosen]
