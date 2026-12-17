"""Complete-manifest production inputs, independent of historical candidate eligibility."""
import json,hashlib,os,tempfile
from pathlib import Path
from functools import lru_cache
import numpy as np
import torch
from .model import pool_heads,correct_gat_vectors
ROOT=Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project')
OUT=ROOT/'outputs/person_candidate_gated_v1/full_v1'
FOLDS=['Commons','Kitchen','Lab','Shop']
PERSON_KEYS=['head_pooled','head_pooled_valid','K','RT','image_hw','view_mask','eye_xyz_cm','scene_scale_cm','head_bbox_norm','head_valid','gat_vector_world','gat_valid']

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def save_json(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp.'+str(os.getpid()));t.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n');t.replace(p)
def save_npz(p,**x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.stem+'.tmp.'+str(os.getpid())+'.npz');np.savez_compressed(t,**x);t.replace(p)
def key(sid):return hashlib.sha256(sid.encode()).hexdigest()[:24]
def rows_path(dataset,fold):return OUT/'manifests'/dataset/fold/'rows.jsonl'
def rows(dataset,fold):
 with rows_path(dataset,fold).open() as f:return [json.loads(l) for l in f]
@lru_cache(maxsize=1)
def mvgt_unavailable():
 p=ROOT/'outputs/person_candidate_gated_v1/full_v1/mvgt_person_union_audit.json'
 if not p.exists():raise RuntimeError('Full MVGT eye availability audit required')
 return json.loads(p.read_text())['unavailable']
def input_reason(row,dataset):
 return mvgt_unavailable().get(row['sample_id']) if dataset=='MVGT' else None
def feature_path(dataset,sid):return OUT/'person_inputs'/dataset/(key(sid)+'.npz')
def run_dir(dataset,fold,seed):return OUT/'runs'/dataset/fold/f'seed{seed}'
def stage_dir(dataset,fold,seed,stage):return run_dir(dataset,fold,seed)/stage
@lru_cache(maxsize=1)
def raw_table():
 from cvgte.w_series import raw_table as rt
 return rt()

def base_inputs(row,dataset,fold,*,semantic=True,geometry=False):
 """No target fields are read. Does not test old candidate masks or eligibility."""
 from experiments.c0500_ray_v1 import data as old,gfie
 from experiments.gfie_c0400_v1 import common as gf
 from cvgte.direction_lookat import lookat_rotation,crop_centre_ray,GAT_BASIS
 from cvgte import factorial_train as ft
 sid=row['sample_id'];cc=old.cache(dataset,fold,sid)
 if dataset=='MVGT':
  with np.load(row['cache_path']) as z:
   a={k:z[k] for k in ['K','RT','image_hw']}
   if geometry:a.update(depth_cm=z['depth_m'],depth_valid=z['depth_valid'])
  views=row['views'];vm=np.ones(6,bool)
  with np.load(row['feature_cache_path']) as z:ids=np.flatnonzero(z['head_available'])
  raw=np.zeros((6,3),np.float32);values=np.asarray(raw_table()[sid]['raw'],np.float32)
  if len(ids)!=len(values):raise ValueError('GaT view mismatch '+sid)
  raw[ids]=values;gv=np.zeros(6,bool);gv[ids]=True
  if semantic:a['semantic']=ft.ss.store('siglip2',sid)['semantic']
 else:
  a=dict(K=np.repeat(gf.KR[None],6,0).astype(np.float32),RT=gf.RT6(),image_hw=np.tile([gf.RH,gf.RW],(6,1)).astype(np.float32))
  views=gf.views6(row);vm=np.array([True]+[False]*5);gv=vm.copy();raw=np.zeros((6,3),np.float32)
  with np.load(gfie.feat_path(sid)) as z:
   raw[0]=z['gat_raw']
   if semantic:a['semantic']=np.concatenate([z['semantic'][None],np.zeros((5,)+z['semantic'].shape,dtype=z['semantic'].dtype)])
  if geometry:
   import cv2
   depth=np.zeros((6,gf.RH,gf.RW),np.float32);depth[0]=cv2.resize(gfie.depth_raster(row),(gf.RW,gf.RH),interpolation=cv2.INTER_NEAREST)
   a.update(depth_cm=depth,depth_valid=depth>0)
 bbox=np.zeros((6,4),np.float32);cor=np.tile(np.eye(3,dtype=np.float32),(6,1,1))
 for j,v in enumerate(views):
  if not vm[j]:continue
  if v.get('head_bbox_xyxy') is not None:bbox[j]=np.asarray(v['head_bbox_xyxy'])/np.array([v['width'],v['height']]*2)
  if gv[j]:cor[j]=lookat_rotation(crop_centre_ray(v))@GAT_BASIS
 world=correct_gat_vectors(torch.from_numpy(raw)[None],torch.from_numpy(cor)[None],torch.from_numpy(a['RT']).float()[None])[0].numpy()
 a.update({k:cc[k] for k in ['head_uv','head_point_valid','head_valid']})
 a.update(eye_xyz_cm=cc['eye_xyz'],scene_scale_cm=cc['scene_scale_m'],view_mask=vm,head_bbox_norm=bbox,gat_vector_world=world,gat_valid=gv)
 return {k:torch.as_tensor(np.array(v,copy=True))[None] for k,v in a.items()}

def labels(row,device='cpu'):
 y=row['supervision']
 return {k:torch.as_tensor(v,device=device,dtype=torch.bool if k.endswith('_valid') else torch.float32)[None] for k,v in y.items()}

def prepare_person(row,dataset,fold,gat=None):
 p=feature_path(dataset,row['sample_id'])
 if p.exists():
  with np.load(p) as z:
   if str(z['sample_id'])!=row['sample_id']:raise ValueError('Feature key mismatch')
  return p
 if dataset=='EgoBody':
  from .egobody import build_inputs
  vis=dict(rule_version=row['visibility_rule_version'],views=row['views'])
  c,_,_,_=build_inputs(row,vis,gat,geometry=False)
 else:c=base_inputs(row,dataset,row.get('person_source_fold',fold))
 with torch.no_grad():pooled,hv=pool_heads(c)
 c.update(head_pooled=pooled,head_pooled_valid=hv)
 values={k:c[k][0].cpu().numpy() for k in PERSON_KEYS}
 # Head pooling is float32; never re-quantized to float16.
 if values['head_pooled'].dtype!=np.float32:raise ValueError('Unexpected head feature precision')
 save_npz(p,sample_id=np.array(row['sample_id']),**values)
 with np.load(p) as z:
  for k,v in values.items():np.testing.assert_array_equal(z[k],v)
 return p

def person_batch(chosen,dataset,device):
 values=[]
 for row in chosen:
  with np.load(feature_path(dataset,row['sample_id'])) as z:values.append({k:z[k] for k in PERSON_KEYS})
 c={k:torch.from_numpy(np.stack([v[k] for v in values])).to(device) for k in PERSON_KEYS}
 y={k:torch.as_tensor(np.asarray([r['supervision'][k] for r in chosen]),device=device,dtype=torch.bool if k.endswith('_valid') else torch.float32) for k in chosen[0]['supervision']}
 return c,y

@lru_cache(maxsize=8)
def ego_projection(recording):
 from experiments.egobody_storage_v1.dataset import calibration
 import cv2
 result={}
 for name,cam in calibration(recording)['cameras'].items():
  K=np.array(cam['rgb_K']);K[0]*=512/1920;K[1]*=384/1080
  dist=np.asarray(cam['rgb_distortion']);mx,my=cv2.initUndistortRectifyMap(K,dist,None,K,(512,384),cv2.CV_32FC1)
  result[name]=(dist,(mx>=0)&(mx<511)&(my>=0)&(my<383))
 return result

def geometry_inputs(row,dataset,fold):
 """Returns full measured cloud for EgoBody, original Pi3X for MVGT, GFIE R5 pool."""
 if dataset!='EgoBody':
  from .prepare_candidates import cloud_for
  c=base_inputs(row,dataset,fold,semantic=False,geometry=True)
  cloud,interval,scale=cloud_for(dataset,row,c['eye_xyz_cm'][0].numpy())
  return c,cloud,interval,scale
 from experiments.egobody_storage_v1.dataset import point_cloud
 from .egobody import CAMERAS
 with np.load(feature_path(dataset,row['sample_id'])) as z:c={k:torch.from_numpy(z[k].copy())[None] for k in PERSON_KEYS}
 support=np.zeros((6,384,512),bool);dist=np.zeros((6,8),np.float32)
 for name in row['exo_rgb_members']:
  i=CAMERAS.index(name);dist[i],support[i]=ego_projection(row['recording'])[name]
 c.update(rgb_support=torch.from_numpy(support)[None],rgb_distortion=torch.from_numpy(dist)[None])
 cloud=point_cloud(row)*100;eye=c['eye_xyz_cm'][0].numpy();scale=float(c['scene_scale_cm'][0])
 depth=np.zeros((6,384,512),np.float32)
 for j in np.flatnonzero(c['view_mask'][0].numpy()):
  rt=c['RT'][0,j].numpy();cam=cloud@rt[:,:3].T+rt[:,3];z=cam[:,2];pixel=cam@c['K'][0,j].numpy().T
  with np.errstate(divide='ignore',invalid='ignore'):uv=pixel[:,:2]/pixel[:,2:]
  good=(z>0)&np.isfinite(uv).all(1)&(uv[:,0]>=0)&(uv[:,0]<512)&(uv[:,1]>=0)&(uv[:,1]<384)
  xy=np.floor(uv[good]).astype(int);d=np.full(384*512,np.inf,np.float32);np.minimum.at(d,xy[:,1]*512+xy[:,0],z[good]);d=d.reshape(384,512)
  depth[j]=np.where(np.isfinite(d)&support[j],d,0)
 c.update(depth_cm=torch.from_numpy(depth)[None],depth_valid=torch.from_numpy(depth>0)[None])
 interval=np.array([.03*scale,np.percentile(np.linalg.norm(cloud-eye,axis=1),95)],np.float32)
 return c,cloud,interval,scale

def candidate_path(dataset,fold,seed,sid):return stage_dir(dataset,fold,seed,'candidates')/'cache'/(key(sid)+'.npz')
def refine_batch(chosen,dataset,fold,seed,device):
 c,y=person_batch(chosen,dataset,'cpu');items=[];sem=[]
 for row in chosen:
  with np.load(candidate_path(dataset,fold,seed,row['sample_id'])) as z:
   if str(z['status'])!='ready':raise ValueError('Explicit empty-candidate record: '+row['sample_id'])
   items.append({k:z[k].copy() for k in ['query_xyz_cm','query_mask','proposal_direction_world','cached_depth_known','cached_occluded']})
  if dataset=='EgoBody':
   from experiments.egobody_storage_v1.dataset import semantic
   f,_=semantic(row);f=np.concatenate([f,np.zeros_like(f[:1])]);sem.append(f)
  elif dataset=='MVGT':
   from cvgte.factorial_train import ss
   sem.append(ss.store('siglip2',row['sample_id'])['semantic'])
  else:
   from experiments.c0500_ray_v1.gfie import feat_path
   with np.load(feat_path(row['sample_id'])) as z:f=z['semantic'];sem.append(np.concatenate([f[None],np.zeros((5,)+f.shape,dtype=f.dtype)]))
 n=max(len(a['query_mask']) for a in items)
 for a in items:
  missing=n-len(a['query_mask']);a['query_xyz_cm']=np.pad(a['query_xyz_cm'],((0,missing),(0,0)));a['query_mask']=np.pad(a['query_mask'],(0,missing))
  for k in ['cached_depth_known','cached_occluded']:a[k]=np.pad(a[k],((0,0),(0,missing)))
 c.update({k:torch.from_numpy(np.stack([a[k] for a in items])) for k in items[0]});c['semantic']=torch.from_numpy(np.stack(sem))
 if dataset=='EgoBody':
  from .egobody import CAMERAS
  ds=[];ms=[]
  for row in chosen:
   d=np.zeros((6,8),np.float32);m=np.zeros((6,384,512),bool)
   for name in row['exo_rgb_members']:
    j=CAMERAS.index(name);d[j],m[j]=ego_projection(row['recording'])[name]
   ds.append(d);ms.append(m)
  c.update(rgb_distortion=torch.from_numpy(np.stack(ds)),rgb_support=torch.from_numpy(np.stack(ms)))
 return {k:v.to(device) for k,v in c.items()},{k:v.to(device) for k,v in y.items()}
