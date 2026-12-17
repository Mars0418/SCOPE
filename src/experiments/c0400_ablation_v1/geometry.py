"""DA3 reconstruction, matching the existing Pi3X image/calibration/filter/raster pipeline."""
import argparse,time,json
import numpy as np,torch,cv2
from .common import *
from .prepare import save_npz
from . import data
from cvgte import factorial_inputs as fi
from cvgte.reconstruction import JointDA3,correspondence_filter,voxel_merge
from cvgte.surface_sampling import rasterize_depth
from cvgte.sampling import radial_interval

def main(shard,shards,smoke=False):
 verify_sources();torch.set_num_threads(4);cv2.setNumThreads(1)
 allrows={r['sample_id']:r for f in FOLDS for r in data.rows('MVGT',f)}
 rs=sorted(allrows.values(),key=lambda r:r['sample_id'])
 if smoke:rs=[next(r for r in rs if r['scene']==s) for s in FOLDS]
 else:rs=rs[shard::shards]
 out=OUT/'geometry_da3';out.mkdir(parents=True,exist_ok=True)
 model=JointDA3();records=[];start=time.time()
 torch.backends.cuda.matmul.allow_tf32=False
 for row in rs:
  sid=row['sample_id'];dest=out/'cache'/(sid.replace('/','__')+'.npz');stamp=dest.with_suffix('.json')
  if dest.exists() and stamp.exists():
   rec=load(stamp);assert sha(dest)==rec['sha256'];records.append(rec);continue
  with np.load(row['cache_path']) as z:a={k:z[k].copy() for k in ['K','RT','image_hw','scene_scale_m']}
  # The frozen proposal cloud was voxelized with the historical cached scale; retain that voxel rule.
  c=fi.cached(row['scene'],sid);eye=c['eye_xyz'];scale=float(c['scene_scale_m'])
  images=[];ks=[]
  for v in row['views']:
   raw=cv2.imread(v['image']);assert raw is not None,v['image']
   image=cv2.cvtColor(raw,cv2.COLOR_BGR2RGB)
   k=np.array(v['K'],np.float32);k[0]*=448/v['width'];k[1]*=336/v['height']
   image=cv2.resize(image,(448,336),interpolation=cv2.INTER_AREA)
   images.append(cv2.undistort(image,k,np.asarray(v['distortion'],float),None,k));ks.append(k)
  poses=np.tile(np.eye(4),(6,1,1));poses[:,:3]=a['RT'];poses=np.linalg.inv(poses)
  geom=model.infer(np.stack(images),np.stack(ks),poses)
  align=geom['alignment']
  assert align['camera_center_relative_rms']<=.1 and max(align['camera_rotation_error_degrees'])<=10,(sid,align)
  valid=geom['valid']&np.isfinite(geom['points']).all(-1)
  h,w=valid.shape[1:];official=np.stack(ks);official[:,0]*=w/448;official[:,1]*=h/336
  refined,support,consistency=correspondence_filter(geom['points'],valid,official,poses)
  assert valid.any(),sid
  interval=radial_interval(eye,geom['points'],valid,.03*scale,95)
  cloud,_=voxel_merge(geom['points'][refined],np.zeros((int(refined.sum()),3),np.uint8),float(a['scene_scale_m'])*.002)
  if len(cloud)>50000:cloud=cloud[np.linspace(0,len(cloud)-1,50000,dtype=int)]
  H,W=map(int,a['image_hw'][0]);depth,dvalid=rasterize_depth(geom['points'],valid,a['K'],poses,H,W)
  assert depth.shape==(6,H,W),depth.shape
  assert len(cloud)>0 and dvalid.any(),sid
  save_npz(dest,dict(proposal_cloud=cloud.astype(np.float32),depth_m=depth.astype(np.float32),depth_valid=dvalid,distance_interval_m=interval,
   eye_xyz=eye,scene_scale_m=np.float32(scale)))
  rec=dict(sample_id=sid,sha256=sha(dest),points=len(cloud),depth_valid_fraction=float(dvalid.mean()),alignment=align,consistency=consistency,
      input_size=[448,336],output_size=[w,h],protocol_sha256=sha(OUT/'protocol.json'))
  write(stamp,rec);records.append(rec)
  write(out/f'progress_{shard}.json',dict(done=len(records),total=len(rs),seconds=time.time()-start))
  if len(records)%10==0:print('DA3',shard,len(records),len(rs),round(time.time()-start),flush=True)
  del geom;torch.cuda.empty_cache()
 name='smoke.json' if smoke else f'shard_{shard}.json'
 write(out/name,dict(status='passed' if smoke else 'complete',records=records,protocol_sha256=sha(OUT/'protocol.json'),seconds=time.time()-start))
 print('DA3_COMPLETE',name,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=4);p.add_argument('--smoke',action='store_true')
 a=p.parse_args();main(a.shard,a.shards,a.smoke)
