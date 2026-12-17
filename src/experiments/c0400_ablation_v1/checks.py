"""Behavioral checks before bulk training: exact baseline, angular masks, sampling and resume."""
import copy,math,json,os
import numpy as np,torch
from cvgte.training import seed_everything
from cvgte.w_series import state_hash
from experiments.gaze_visibility_count_v1.model import InteractionScorer
from experiments.gaze_visibility_count_v1.inputs import Dataset as OldMVGT
from experiments.c0400_lossweight_v1.common import make_loss
from .common import *
from . import data
from .model import build,AblationBlock
def main():
 verify_sources();torch.set_num_threads(4)
 reports=[]
 for dataset,fold in [('MVGT','Commons'),('GFIE','official')]:
  cfg=Config(dataset,fold,'B0',42);data.verify_inputs(cfg)
  ds=data.Dataset(cfg,'train');ix=ds.usable_indices()[:2];x,y,ids=ds.batch(ix,'cpu')
  model,args=build(cfg.spec,42);seed_everything(42);ref=InteractionScorer(**args)
  assert state_hash(model)==state_hash(ref)
  if dataset=='MVGT':
   rows=[ds.rows[i] for i in ix];lab=ds.lab
   old=OldMVGT(rows,fold,'C0400',lab);xx,yy,_=old.batch(range(len(rows)),'cpu')
   assert set(x)==set(xx)
   for k in x:torch.testing.assert_close(x[k],xx[k],rtol=0,atol=0)
   for k in y:torch.testing.assert_close(y[k],yy[k],rtol=0,atol=0)
  else:
   from experiments.gfie_c0400_v1 import train as old
   from experiments.c0400_lossweight_v1.prepare_gfie_dataeye import input_path
   old.input_path=input_path
   reference=old.Dataset([ds.rows[i] for i in ix]);xx,yy,_=reference.batch(range(len(ix)),'cpu')
   for k in x:torch.testing.assert_close(x[k],xx[k],rtol=0,atol=0)
   for k in y:torch.testing.assert_close(y[k],yy[k],rtol=0,atol=0)
  loss=make_loss(1. if dataset=='MVGT' else 0.)
  p,q=model(x),ref(x)
  for k in q:torch.testing.assert_close(p[k],q[k],rtol=0,atol=0)
  torch.testing.assert_close(loss(p,y,x,10.)[0],loss(q,y,x,10.)[0],rtol=0,atol=0)
  opt=torch.optim.Adam(model.parameters(),lr=1e-4)
  def step():
   opt.zero_grad();v=loss(model(x),y,x,10.)[0];v.backward();opt.step()
  step();sd=copy.deepcopy(model.state_dict());od=copy.deepcopy(opt.state_dict())
  step();expected=state_hash(model);model.load_state_dict(sd);opt.load_state_dict(od);step();assert state_hash(model)==expected
  reports.append(dict(dataset=dataset,bitwise_input=True,bitwise_forward_loss=True,resume_exact=True,samples=ids))
  del model,ref,opt,x,y,p,q
 # Handcrafted angles distinguish a hard mask from a small weight and test the no-angle mode.
 theta=torch.tensor([0.,10.,20.,40.])*math.pi/180
 directions=torch.stack([torch.sin(theta),torch.zeros_like(theta),torch.cos(theta)],-1)[None]
 current=torch.tensor([[0.,0.,1.]]);mask=torch.ones(1,4,dtype=torch.bool)
 torch.manual_seed(42);q=torch.randn(1,16);points=torch.randn(1,4,16);geometry=torch.randn(1,4,9)
 for mode,half in [('none',15.),('hard',15.),('hard',30.),('soft',15.)]:
  block=AblationBlock(16,4,cone=True);block.mode=mode;block.sigma=15.;block.half_angle=half
  _,_,w=block(q,points,geometry,directions,current,mask)
  assert torch.isfinite(w).all() and torch.allclose(w.sum(-1),torch.ones(1))
  if mode=='hard':
   assert (w[theta[None]>math.radians(half)]==0).all()
   _,_,wf=block(q,points,geometry,-directions,current,mask)
   assert block.last_fallback.all() and (wf>0).sum()==1
  if mode=='none':
   block.angular_strength.data.fill_(10.)
   _,_,w2=block(q,points,geometry,directions,-current,mask)
   torch.testing.assert_close(w,w2,rtol=0,atol=0)
 prep_checks=check_preparation()
 write(OUT/'checks_cpu.json',dict(status='passed',protocol_sha256=sha(OUT/'protocol.json'),baseline=reports,hard_mask_and_fallback=True,true_no_angle=True,preparation=prep_checks,utc=now()))
 print('CPU_CHECKS_PASSED',flush=True)
def check_preparation():
 from . import prepare
 from experiments.gaze_interaction_v1 import sampling
 from experiments.gfie_c0400_v1 import common as gf
 from cvgte.surface_sampling import rasterize_depth
 from experiments.mv_direction_fusion_v1 import train as mvd
 from cvgte.training import read_jsonl
 results=[]
 for ds,fold in [('MVGT','Commons'),('GFIE','official')]:
  cfg=Config(ds,fold,'B0',42)
  candidates=data.rows(ds,fold)
  selected=[next(r for r in candidates if r['split']==s and data.audit(cfg)[r['sample_id']]['usable']) for s in ['train','val','test']]
  for row in selected:
   sid=row['sample_id'];c=data.condition(cfg,row)
   if ds=='MVGT':
    with np.load(row['cache_path']) as a:cloud=a['proposal_cloud']
    eye,direction,scale=c['eye_xyz'],c['direction_world'],float(c['scene_scale_m'])
    expected=data.old.cached(fold,sid)['points_400']
    geo,mask,L=prepare.mvdir_features(cfg,row);ref=mvd.build(fold,sid,row)
    np.testing.assert_array_equal(geo,ref['geo']);np.testing.assert_array_equal(mask,ref['mask']);np.testing.assert_array_equal(L,ref['L'])
   else:
    D=np.load(row['depth']).astype(np.float32)*gf.CM;D[~np.isfinite(D)|(D<=0)]=0
    vv,uu=np.mgrid[3:gf.H0:6,3:gf.W0:6];z=D[vv,uu];mask=z>0
    cloud=prepare.backproject(uu[mask]+.5,vv[mask]+.5,z[mask]).astype(np.float32)
    eye,direction,scale=prepare.gfie_sampling_parameters(row,c);expected=c['points']
   sampling.CONFIG['sigma_degrees']=15.
   points,ids,meta=sampling.select(cloud,eye,direction,c['distance_interval_m'],scale,sid,400)
   np.testing.assert_array_equal(points,expected)
   for sigma,budget in [(10.,400),(30.,400),(15.,200),(15.,800)]:
    sampling.CONFIG['sigma_degrees']=sigma
    p,idx,_=sampling.select(cloud,eye,direction,c['distance_interval_m'],scale,sid,budget)
    assert len(p)<=budget and np.array_equal(p,cloud[idx])
   sampling.CONFIG['sigma_degrees']=15.
   results.append(dict(dataset=ds,sample_id=sid,exact_400_replay=True,varied_sampling_real_subset=True))
 # Validate geometry-only MVDir inference against saved predictions (no labels passed).
 for ds,fold in [('MVGT','Commons'),('GFIE','official')]:
  cfg=Config(ds,fold,'D1',42);net=mvd.MVDir(False,False).eval()
  ck=torch.load(cfg.upstream,map_location='cpu',weights_only=False);net.load_state_dict(ck.get('state_dict',ck))
  oldpath=cfg.upstream.parent/('predictions.jsonl' if ds=='MVGT' else 'best_nll_predictions_test.jsonl')
  saved=read_jsonl(oldpath)[:3]
  rows={r['sample_id']:r for r in data.rows(ds,fold)}
  if ds=='GFIE':
   a=dict(np.load(cfg.upstream.parent/'geometry.npz'));index={str(s):i for i,s in enumerate(a['sid'])}
  for r in saved:
   sid=r.get('sid',r.get('sample_id'))
   if ds=='MVGT':geo,mask,L=prepare.mvdir_features(cfg,rows[sid])
   else:
    i=index[sid];geo,mask,L=a['geo'][i],a['mask'][i],a['frame'][i]
   with torch.inference_mode():mu,_=net(dict(geo=torch.from_numpy(geo[None]),mask=torch.from_numpy(mask[None])))
   actual=L@mu[0].numpy();actual/=np.linalg.norm(actual)
   expected=np.array(r.get('dir_world',r.get('direction_world')));expected/=np.linalg.norm(expected)
   np.testing.assert_allclose(actual,expected,rtol=0,atol=2e-5)
  results.append(dict(dataset=ds,mvdir_checkpoint_prediction_replay=True,n=len(saved)))
 # Catch height/width inversion with a non-square camera raster.
 points=np.array([[[[2.,1.,1.]]]]);valid=np.ones((1,1,1),bool)
 depth,mask=rasterize_depth(points,valid,np.eye(3)[None],np.eye(4)[None],3,5)
 assert depth.shape==(1,3,5) and depth[0,1,2]==1
 return results

if __name__=='__main__':main()
