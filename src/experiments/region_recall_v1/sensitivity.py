"""Initial-direction sensitivity of frozen C0400 B0 (best_loss, seeds 42/43), test split only, no training.
Each condition rotates the initial direction by delta degrees about a random axis perpendicular to it
(same axis for both seeds), rebuilds the 400 WSE candidates with the original sampler, rotates the head
frame like the D1 pipeline, and re-runs the frozen model. 'gt' uses T - E_input (oracle, labels used to
build input ONLY in this labelled condition). Baseline 'ray' = nearest-to-eye cloud point within 1.5 deg
of the (perturbed) ray. GFIE uses the existing 3145-frame test subset (features exist only there)."""
import os,sys,json,hashlib,numpy as np,torch
from multiprocessing import get_context
from experiments.c0400_ablation_v1.common import Config,ROOT,load,write,sha,now
from experiments.c0400_ablation_v1 import data
from experiments.c0400_ablation_v1.model import build
from experiments.c0400_ablation_v1.prepare import rotated_condition,gfie_sampling_parameters,backproject
from experiments.gaze_interaction_v1 import sampling
from experiments.gfie_c0400_v1 import common as gf
from cvgte import factorial_inputs as fi,factorial_train as ft
from cvgte import direction_swap_experiment as ds
from cvgte.training import read_jsonl
from cvgte.uniform_decode import decode_prediction
OUT=ROOT/'outputs/region_recall_v1/sensitivity'
CONDS=['0','5','10','20','30','gt']
unit=lambda v:np.asarray(v,float)/np.linalg.norm(v)
def angle(a,b):return float(np.degrees(np.arccos(np.clip(unit(a)@unit(b),-1,1))))
def perturb(d,deg,sid):
 d=unit(d)
 if deg==0:return d
 rng=np.random.default_rng(int.from_bytes(hashlib.sha256(f'{sid}:{deg}'.encode()).digest()[:8],'little'))
 a=rng.normal(size=3);a-=(a@d)*d;a=unit(a);t=np.radians(deg)
 return unit(d*np.cos(t)+np.cross(a,d)*np.sin(t))
_CFG=None;_LAB=None
def init(cfg):
 global _CFG,_LAB;_CFG=cfg;torch.set_num_threads(1);sampling.CONFIG['sigma_degrees']=15.
 _LAB={r['sample_id']:r for r in read_jsonl(ds.V2/'evaluation_only.jsonl')} if cfg.dataset=='MVGT' else None
def target_eye(cfg,row):
 if cfg.dataset=='MVGT':
  lab=_LAB.get(row['sample_id'],{});return ds.valid_point(lab.get('target_3d',{})),ds.valid_point(lab.get('eye_3d',{}))
 return np.asarray(row['target_cm'],float),np.asarray(row['eye_cm'],float)
def build_items(row):
 cfg=_CFG;sid=row['sample_id'];T,Eref=target_eye(cfg,row)
 if T is None:return sid,None
 if cfg.dataset=='MVGT':
  c=dict(fi.cached(cfg.fold,sid))
  with np.load(row['cache_path']) as z:a={k:z[k].copy() for k in ['proposal_cloud','K','RT','image_hw','depth_m','depth_valid']}
  cloud=a.pop('proposal_cloud');sem=ft.ss.store('siglip2',sid)['semantic'];eye=c['eye_xyz'];d0=c['direction_world'];scale=float(c['scene_scale_m'])
 else:
  with np.load(data.GF_INPUT/'inputs'/(sid.replace('/','__')+'.npz')) as z:c={k:z[k] for k in z.files}
  D=np.load(row['depth']).astype(np.float32)*gf.CM;D[~np.isfinite(D)|(D<=0)]=0
  vv,uu=np.mgrid[3:gf.H0:6,3:gf.W0:6];z=D[vv,uu];m=z>0;cloud=backproject(uu[m]+.5,vv[m]+.5,z[m]).astype(np.float32)
  dm=np.zeros((6,gf.RH,gf.RW),np.float32);dm[0]=c['depth0'].astype(np.float32)
  a=dict(K=np.repeat(gf.KR[None],6,0).astype(np.float32),RT=gf.RT6(),image_hw=np.tile([gf.RH,gf.RW],(6,1)).astype(np.float32),depth_m=dm,depth_valid=dm>0)
  f=data.npz(str(gf.feat_path(sid)));sem=np.zeros((6,)+f['semantic'].shape,np.float32);sem[0]=f['semantic']
  eye,d0,scale=gfie_sampling_parameters(row,c)
 out={}
 for cond in CONDS:
  d=unit(T-np.asarray(c['eye_xyz'],float)) if cond=='gt' else perturb(d0,int(cond),sid)
  cc=rotated_condition(c,d.astype(np.float32),a['RT']) if cond!='0' else c
  pts,ids,_=sampling.select(cloud,eye,d,c['distance_interval_m'],scale,sid,400)
  mask=fi.input_mask(pts,a) if len(pts) else np.zeros(0,bool)
  dl=cloud.astype(float)-np.asarray(eye,float);r=np.linalg.norm(dl,axis=1);th=np.degrees(np.arccos(np.clip(dl@d/np.maximum(r,1e-9),-1,1)))
  near=np.where(th<=1.5)[0];ray=cloud[near[r[near].argmin()]] if len(near) else cloud[th.argmin()]
  x=dict(a);x.update({k:cc[k] for k in data.CK});x.update(scene_scale_m=cc['scene_scale_m'],direction_world=np.asarray(d,np.float32),semantic=sem,query_xyz_m=pts,query_mask=mask)
  out[cond]=dict(x=x if mask.any() else None,init_angle=angle(d,T-Eref) if Eref is not None else None,ray_err=float(np.linalg.norm(ray-T)),
     ray_angle=angle(ray-Eref,T-Eref) if Eref is not None else None,nearest=float(np.linalg.norm(pts-T,axis=1).min()) if len(pts) else None)
 return sid,dict(T=T,E=Eref,conds=out)
def collate(items):
 n=max(len(x['query_mask']) for x in items)
 for x in items:
  s=len(x['query_mask']);x['query_xyz_m']=np.pad(x['query_xyz_m'],((0,n-s),(0,0)));x['query_mask']=np.pad(x['query_mask'],(0,n-s))
 return {k:torch.from_numpy(np.stack([np.asarray(a[k]) for a in items])) for k in items[0]}
def main(dataset,fold):
 torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK','8'))//2)
 cfgs={s:Config(dataset,fold,'B0',s) for s in [42,43]};cfg=cfgs[42]
 models={}
 for s,c in cfgs.items():
  src=os.environ.get('SENS_SRC','B0')
  if src=='B0':ck=load(c.run/'result.json')['selections']['best_loss']['checkpoint']
  else:
   from experiments.stable_dirpert_v1.common import run_dir;ck=run_dir(fold,src,s)/'best_loss.pt'
  m,_=build(c.spec,s)
  m.load_state_dict(torch.load(ck,map_location='cpu',weights_only=False)['state_dict']);models[s]=m.eval()
 test=data.Dataset(cfg,'test',labels=False);rows=[test.rows[i] for i in test.usable_indices()]
 lim=int(os.environ.get('SENS_LIMIT','0'));rows=rows[:lim] if lim else rows
 ns=int(os.environ.get('NSHARD','1'));sh=int(os.environ.get('SHARD','0'));rows=rows[sh::ns]
 out=(OUT if os.environ.get('SENS_SRC','B0')=='B0' else OUT.parent/('sensitivity_'+os.environ['SENS_SRC']))/dataset/fold/(f'shard{sh}of{ns}' if ns>1 else '');out.mkdir(parents=True,exist_ok=True);recs=[];buf=[]
 def flush():
  for cond in CONDS:
   ok=[(sid,s) for sid,s in buf if s['conds'][cond]['x'] is not None]
   if not ok:continue
   x=collate([s['conds'][cond]['x'] for _,s in ok])
   with torch.inference_mode():
    for seed,m in models.items():
     G=decode_prediction(m(x),x,'global_mean')['gaze_xyz_m'].numpy()
     for (sid,s),g in zip(ok,G):
      E=s['E'];recs.append(dict(sample_id=sid,cond=cond,seed=seed,err=float(np.linalg.norm(g-s['T'])),
        angle=angle(g-E,s['T']-E) if E is not None else None,**{k:v for k,v in s['conds'][cond].items() if k!='x'}))
  buf.clear()
 w=int(os.environ.get('SLURM_CPUS_PER_TASK','8'))
 # Bounded chunks: imap let built inputs pile up faster than CPU inference consumed them (GFIE OOM in 14145_4).
 with get_context('spawn').Pool(w,initializer=init,initargs=(cfg,)) as pool:
  for c0 in range(0,len(rows),4*w):
   for sid,s in pool.map(build_items,rows[c0:c0+4*w],chunksize=2):
    if s is not None:buf.append((sid,s))
    if len(buf)>=8:flush()
   print('SENS',dataset,fold,c0,len(rows),flush=True)
 flush()
 p=out/'per_sample.jsonl';p.write_text(''.join(json.dumps(r)+'\n' for r in recs))
 write(out/'meta.json',dict(dataset=dataset,fold=fold,conds=CONDS,n_rows=len(rows),records=len(recs),limit=lim,utc=now()))
 print('DONE',dataset,fold,len(recs),flush=True)
if __name__=='__main__':
 jobs=[('MVGT','Commons'),('MVGT','Kitchen'),('MVGT','Lab'),('MVGT','Shop'),('GFIE','official')]
 i=int(sys.argv[1])
 if i>=4:os.environ.update(NSHARD='4',SHARD=str(i-4));i=4
 main(*jobs[i])
