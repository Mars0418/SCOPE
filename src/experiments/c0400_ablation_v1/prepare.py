"""Input-only WSE overlays. CPU preparation is bounded separately from GPU training."""
import argparse,os,time,json,math
from multiprocessing import get_context
import numpy as np,torch
from .common import *
from . import data
from cvgte import factorial_inputs as fi
from cvgte.training import read_jsonl
from experiments.gaze_interaction_v1 import sampling
from experiments.gfie_c0400_v1 import common as gf
from experiments.gfie_c0400_v1.prepare import backproject

def save_npz(path,values):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 tmp=path.with_suffix('.tmp.npz');np.savez_compressed(tmp,**values);tmp.replace(path)
def rotated_condition(c,direction,RT):
 c=dict(c);new=fi.local_frame(direction,RT).astype(np.float32)
 meta=c['head_metadata'].copy()
 meta[:,:3]=meta[:,:3]@c['local_frame'].astype(float).T@new.astype(float)
 c.update(local_frame=new,head_metadata=meta,direction_world=np.asarray(direction,np.float32))
 return c

def mvdir_features(cfg,row):
 from experiments.mv_direction_fusion_v1 import train as original
 from cvgte.direction_lookat import lookat_rotation,crop_centre_ray,GAT_BASIS
 c=fi.cached(cfg.fold,row['sample_id']);E=np.asarray(c['eye_xyz'],float)
 w1=np.asarray(c['direction_world'],float);w1=w1/np.linalg.norm(w1);L=original.local_frame(w1)
 with np.load(original.FE/(row['sample_id'].replace('/','__')+'.npz')) as z:
  ids=z['ids'];gat=z['gat_dir']
 with np.load(row['cache_path']) as z:RT=z['RT'].astype(float)
 unit=lambda v:v/np.linalg.norm(v)
 geo=np.zeros((6,19),np.float32);mask=np.zeros(6,bool)
 for j,i in enumerate(ids[:6]):
  R,t=RT[i,:,:3],RT[i,:,3];view=row['views'][i]
  A=lookat_rotation(crop_centre_ray(view))@GAT_BASIS;Rl=L.T@R.T@A
  g=unit(L.T@R.T@unit(A@unit(gat[j])));toc=unit(L.T@(-R.T@t-E))
  x1,y1,x2,y2=view['head_bbox_xyxy'];W,H=view['width'],view['height']
  geo[j]=np.r_[Rl.ravel(),g,toc,[g@toc,np.log(max((x2-x1)*(y2-y1),1))/2-5,
      float(x1<=2 or y1<=2 or x2>=W-2 or y2>=H-2),np.log(np.linalg.norm(-R.T@t-E)/float(c['scene_scale_m']))]]
  mask[j]=True
 assert mask.any()
 return geo,mask,L

def directions(cfg):
 path=cfg.inputs/'directions.npz';meta=cfg.inputs/'directions.json'
 if path.exists():
  m=load(meta);assert sha(path)==m['sha256'] and sha(cfg.upstream)==m['checkpoint_sha256']
  return path
 from experiments.mv_direction_fusion_v1.train import MVDir
 assert cfg.upstream.exists(),cfg.upstream
 model=MVDir(False,False).eval();ck=torch.load(cfg.upstream,map_location='cpu',weights_only=False)
 model.load_state_dict(ck['state_dict'] if 'state_dict' in ck else ck)
 rs=data.rows(cfg.dataset,cfg.fold);values=[]
 gf_index=None
 if cfg.dataset=='GFIE':
  a=dict(np.load(ROOT/'outputs/mvdir_gfie_geo_v1/seed42/geometry.npz'))
  gf_index={str(s):i for i,s in enumerate(a['sid'])}
 with torch.inference_mode():
  for start in range(0,len(rs),128):
   block=rs[start:start+128]
   if cfg.dataset=='MVGT':features=[mvdir_features(cfg,r) for r in block]
   else:
    features=[(a['geo'][gf_index[r['sample_id']]],a['mask'][gf_index[r['sample_id']]],a['frame'][gf_index[r['sample_id']]]) for r in block]
   geo=torch.from_numpy(np.stack([x[0] for x in features]));mask=torch.from_numpy(np.stack([x[1] for x in features]))
   mu,_=model(dict(geo=geo,mask=mask))
   world=np.einsum('nij,nj->ni',np.stack([x[2] for x in features]),mu.numpy());world/=np.linalg.norm(world,axis=1,keepdims=True)
   values.extend(world.astype(np.float32))
 save_npz(path,dict(sid=np.array([r['sample_id'] for r in rs]),direction=np.array(values)))
 write(meta,dict(checkpoint=str(cfg.upstream),checkpoint_sha256=sha(cfg.upstream),sha256=sha(path),samples=len(rs),inference_features='geometry only; target labels not passed to model',utc=now()))
 return path

def gfie_sampling_parameters(row,c):
 # Preserve the exact floating-point inputs used by the original WSE builder.
 # Its stored float32 cache rounds the annotation eye, scene scale and fused direction.
 from cvgte import w_series as w1
 from experiments.gfie_c0400_v1.prepare import unit
 raw=data.npz(str(gf.feat_path(row['sample_id'])))['gat_raw'].astype(float)
 eye=np.asarray(row['eye_cm'],float)
 r0=load(gf.BASE/'r0.json')['r0']
 direction,_,_=w1.fuse_views(gf.views6(row),unit(raw)[None],np.array([True,False,False,False,False,False]),
    gf.RT6(),eye,np.array([np.linalg.norm(raw)]),r0)
 assert np.allclose(direction,c['direction_world'],rtol=0,atol=1e-6)
 return eye,direction,float(np.linalg.norm(eye))

_CTX=None;_DIR=None
def init_worker(cfg):
 global _CTX,_DIR
 _CTX=cfg;torch.set_num_threads(1)
 import cv2;cv2.setNumThreads(1)
 sampling.CONFIG['sigma_degrees']=cfg.spec['sampling_sigma']
 if cfg.variant=='D1':
  a=dict(np.load(cfg.inputs/'directions.npz'));_DIR={str(s):d for s,d in zip(a['sid'],a['direction'])}

def prepare_one(row):
 cfg=_CTX;sid=row['sample_id'];p=cfg.cache(sid)
 stamp=p.with_suffix('.json')
 if p.exists() and stamp.exists():
  rec=load(stamp);assert sha(p)==rec['cache_sha256'] and rec['protocol_sha256']==sha(OUT/'protocol.json');return rec
 n=cfg.spec['budget']
 if cfg.dataset=='MVGT':
  c=dict(fi.cached(cfg.fold,sid))
  with np.load(row['cache_path']) as z:a={k:z[k].copy() for k in ['proposal_cloud','K','RT','image_hw','depth_m','depth_valid']}
  if cfg.variant=='M1':
   with np.load(OUT/'geometry_da3/cache'/(sid.replace('/','__')+'.npz')) as z:
    a.update({k:z[k] for k in ['proposal_cloud','depth_m','depth_valid']})
    c['distance_interval_m']=z['distance_interval_m']
  cloud=a['proposal_cloud']
 else:
  with np.load(data.GF_INPUT/'inputs'/(sid.replace('/','__')+'.npz')) as z:c={k:z[k] for k in z.files}
  D=np.load(row['depth']).astype(np.float32)*gf.CM;D[~np.isfinite(D)|(D<=0)]=0
  vv,uu=np.mgrid[3:gf.H0:6,3:gf.W0:6];z=D[vv,uu];m=z>0
  cloud=backproject(uu[m]+.5,vv[m]+.5,z[m]).astype(np.float32)
  dm=np.zeros((6,gf.RH,gf.RW),np.float32);dm[0]=c['depth0'].astype(np.float32)
  a=dict(K=np.repeat(gf.KR[None],6,0).astype(np.float32),RT=gf.RT6(),image_hw=np.tile([gf.RH,gf.RW],(6,1)).astype(np.float32),depth_m=dm,depth_valid=dm>0)
 if cfg.variant=='D1':c=rotated_condition(c,_DIR[sid],a['RT'])
 eye,direction,scale=c['eye_xyz'],c['direction_world'],float(c['scene_scale_m'])
 if cfg.dataset=='GFIE':
  eye,original_direction,scale=gfie_sampling_parameters(row,c if cfg.variant!='D1' else data.npz(str(data.GF_INPUT/'inputs'/(sid.replace('/','__')+'.npz'))))
  if cfg.variant!='D1':direction=original_direction
 points,ids,meta=sampling.select(cloud,eye,direction,c['distance_interval_m'],scale,sid,n)
 mask=fi.input_mask(points,a) if len(points) else np.zeros(0,bool)
 values={k:c[k] for k in data.CK}
 values.update(scene_scale_m=c['scene_scale_m'],distance_interval_m=c['distance_interval_m'],direction_world=c['direction_world'],points=points,mask=mask,source_indices=ids)
 if cfg.dataset=='GFIE':values['depth0']=c['depth0']
 assert np.array_equal(points,cloud[ids]);assert not {'target_xyz','target_cm','gaze_uv'}&set(values)
 save_npz(p,values)
 rec=dict(sample_id=sid,split=row['split'],usable=bool(mask.any()),reason=None if mask.any() else 'no_supported_candidate',
  selected=len(points),supported=int(mask.sum()),meta=meta,cache_sha256=sha(p),protocol_sha256=sha(OUT/'protocol.json'))
 write(stamp,rec);return rec

def main(cfg):
 verify_sources();torch.set_num_threads(4);cfg.inputs.mkdir(parents=True,exist_ok=True)
 if (cfg.inputs/'prepared.json').exists():data.verify_inputs(cfg);print('PREP_ALREADY_COMPLETE',cfg);return
 if cfg.variant=='D1':directions(cfg)
 rs=data.rows(cfg.dataset,cfg.fold);start=time.time();records=[]
 with get_context('spawn').Pool(int(os.environ.get('PREP_WORKERS','4')),initializer=init_worker,initargs=(cfg,)) as pool:
  for rec in pool.imap(prepare_one,rs,chunksize=2):
   records.append(rec)
   if len(records)%100==0:
    write(cfg.inputs/'progress.json',dict(done=len(records),total=len(rs),seconds=time.time()-start))
    print('PREP',cfg,len(records),len(rs),round(time.time()-start),flush=True)
 assert [x['sample_id'] for x in records]==[r['sample_id'] for r in rs]
 p=cfg.inputs/'audit.jsonl';p.write_text(''.join(json.dumps(x)+'\n' for x in records))
 write(cfg.inputs/'prepared.json',dict(status='complete',dataset=cfg.dataset,fold=cfg.fold,variant=cfg.variant,seed=cfg.seed,
  samples=len(rs),usable=sum(x['usable'] for x in records),audit_sha256=sha(p),protocol_sha256=sha(OUT/'protocol.json'),
  seconds=time.time()-start,counts={s:dict(total=sum(r['split']==s for r in records),usable=sum(r['split']==s and r['usable'] for r in records)) for s in ['train','val','test']}))
 print('PREP_COMPLETE',cfg,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();add_args(p);main(parse_config(p.parse_args()))
