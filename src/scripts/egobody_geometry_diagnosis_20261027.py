"""Independent read-only diagnosis of cached EgoBody Pi3X filtering."""
from pathlib import Path
import sys,os,json,datetime
import numpy as np
R=Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project')
sys.path.insert(0,str(R/'src'))
G=R/'outputs/egobody_gaze400_noh52_v1/curves/cases_20261026_232155_EDT'
D=G/'diagnosis_20261027';D.mkdir(exist_ok=True)
from experiments.egobody_gaze400_v1.prepare import Extractor
from experiments.egobody_gaze400_v1.base import raw_dir,raw_meta
from cvgte.reconstruction import correspondence_filter,voxel_merge
from cvgte.sampling import align_camera_centers
import cv2,torch
torch.set_num_threads(2);cv2.setNumThreads(1)
from experiments.egobody_gaze400_v1.prepare import gt_source
from cvgte.reconstruction import JointPi3X
from cvgte.surface_sampling import rasterize_depth
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def stats(x):return dict(median=float(np.median(x)),p95=float(np.percentile(x,95)),max=float(np.max(x)))
save(D/'gpu_allocation.json',dict(job_id=os.environ.get('SLURM_JOB_ID'),node=os.environ.get('SLURMD_NODENAME'),physical_gpu_idx=os.environ.get('SLURM_JOB_GPUS'),started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
reader=gt_source().ArchiveReader();cams=json.loads((R/'outputs/egobody_gaze400_v1/cameras.json').read_text());model=JointPi3X()
results=[]
for case in json.loads((G/'selection.json').read_text())['cases']:
 if case['case_id'] not in ['mixed_s42__worst','kitchen_gfloor_s42__worst']:continue
 row=case['row'];ims=[];Ks=[];RTs=[]
 ex=object.__new__(Extractor);ex.remaps={}
 for cam,e in row['rgb_entries'].items():
  c=cams[row['recording']][cam];raw=cv2.imdecode(np.frombuffer(reader.read('kinect_color.zip',e),np.uint8),cv2.IMREAD_COLOR)
  raw=cv2.cvtColor(raw,cv2.COLOR_BGR2RGB)
  im,K=ex.undistort(raw,np.array(c['K']),np.array(c['distortion']),(448,336),cam)
  ims.append(im);Ks.append(K);RTs.append(c['RT'])
 Ks=np.stack(Ks);RTs=np.array(RTs);poses=np.tile(np.eye(4),(len(RTs),1,1));poses[:,:3]=RTs;poses=np.linalg.inv(poses)
 geo=model.infer(np.stack(ims),Ks,poses);good=geo['valid']&np.isfinite(geo['points']).all(-1)
 a=geo['alignment'];rot=np.array(a['rotation']);trans=np.array(a['translation']);scale=a['scale']
 predposes=geo['predicted_poses'].copy();predposes[:,:3,:3]=rot@predposes[:,:3,:3];predposes[:,:3,3]=scale*(predposes[:,:3,3]@rot.T)+trans
 variants={}
 for tag,kk,pp,tol in [('official_3pct',Ks,poses,.03),('official_5pct',Ks,poses,.05),('official_8pct',Ks,poses,.08),('predicted_rays_3pct',geo['K'],predposes,.03)]:
  ref,_,report=correspondence_filter(geo['points'],good,kk,pp,relative_tolerance=tol)
  variants[tag]=report
  if tag=='official_3pct':filtered=ref
 reproj={}
 yy,xx=np.mgrid[:336,:448];uvgrid=np.stack([xx,yy],-1)
 for tag,kk,pp in [('official',Ks,poses),('predicted',geo['K'],predposes)]:
  rt=np.linalg.inv(pp)[:,:3];rr=[]
  for i in range(len(ims)):
   cam=geo['points'][i]@rt[i,:,:3].T+rt[i,:,3];pix=cam@kk[i].T;uv=pix[...,:2]/pix[...,2:]
   rr.append(stats(np.linalg.norm(uv-uvgrid,axis=-1)[good[i]]))
  reproj[tag]=rr
 old=json.loads(raw_meta(row).read_text())
 with np.load(raw_dir(row)/'geometry.npz') as z: cached=z['proposal_cloud'];S=float(z['scene_scale_m'])
 cloud,_=voxel_merge(geo['points'][filtered],np.zeros((int(filtered.sum()),3),np.uint8),S*.002)
 equal=cloud.shape==cached.shape and bool(np.allclose(cloud,cached,atol=1e-4,rtol=1e-4))
 dense=geo['points'][good];sel=np.linspace(0,len(dense)-1,min(10000,len(dense))).astype(int)
 np.savez_compressed(G/case['case_id']/'unfiltered_pi3x_diagnostic.npz',points=dense[sel])
 result=dict(case_id=case['case_id'],sample_id=case['sample_id'],cached_proposal_points=len(cached),rerun_proposal_points=len(cloud),rerun_matches_cached_cloud=equal,alignment=a,filter_variants=variants,self_reprojection_px=reproj,display_unfiltered_points=len(sel),note='Re-run unfiltered Pi3X cloud for diagnosis only; frozen inputs and candidate probabilities unchanged.')
 save(G/case['case_id']/'geometry_diagnosis.json',result);results.append(result)
 print(json.dumps(result),flush=True)
reader.close();save(D/'geometry_diagnosis.json',dict(status='complete',results=results))
