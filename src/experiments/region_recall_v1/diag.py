"""Stage-1 diagnostic: region proposals from frozen C0400 B0 checkpoints (no training).
For every test sample: recompute candidate probabilities, extract K probability-mass regions by
greedy 3D NMS, and measure recall@K, oracle bounds and long-tail metrics. Labels are used only
for metrics, never for building regions. Units follow the stored predictions (cm)."""
import sys,os,json,numpy as np,torch
DEV=os.environ.get("DIAG_DEVICE","cuda");LIMIT=int(os.environ.get("DIAG_LIMIT","0"))
from pathlib import Path
from cvgte.uniform_decode import decode_prediction
from cvgte import direction_swap_experiment as ds
from cvgte.training import read_jsonl
from experiments.c0400_ablation_v1.common import Config,ROOT,load,write,sha,now
from experiments.c0400_ablation_v1 import data
from experiments.c0400_ablation_v1.model import build
OUT=ROOT/'outputs/region_recall_v1'
RADII=[25.,50.];KMAX=8;HIT=25.

def regions(X,P,r,kmax=KMAX):
 """Greedy NMS on probability: highest remaining point seeds a region, absorbs points within r."""
 left=np.ones(len(P),bool);out=[]
 while left.any() and len(out)<kmax:
  i=np.where(left)[0][P[left].argmax()]
  m=left&(np.linalg.norm(X-X[i],axis=1)<=r)
  w=P[m];mass=float(w.sum())
  centre=(w[:,None]*X[m]).sum(0)/max(mass,1e-12)
  out.append(dict(seed=i,mass=mass,mean=centre,members=np.where(m)[0]));left&=~m
 out.sort(key=lambda z:-z['mass']);return out

def sample_metrics(X,P,T,G):
 d=np.linalg.norm(X-T,axis=1);o=dict(err=float(np.linalg.norm(G-T)),nearest_candidate=float(d.min()),
   mass_within25=float(P[d<25].sum()),mass_within50=float(P[d<50].sum()),
   argmax_err=float(d[P.argmax()]))
 for r in RADII:
  R=regions(X,P,r);tag=f'r{int(r)}'
  mean_err=np.array([np.linalg.norm(z['mean']-T) for z in R])
  contains=np.array([d[z['members']].min()<=HIT for z in R])
  o[tag+'_n_regions']=len(R);o[tag+'_masses']=[round(z['mass'],5) for z in R]
  o[tag+'_mean_err']=mean_err.round(3).tolist();o[tag+'_contains']=contains.tolist()
  o[tag+'_top1_mean_err']=float(mean_err[0])
  for k in [1,2,3,4,8]:
   o[f'{tag}_recall_mean@{k}']=bool((mean_err[:k]<=HIT).any())
   o[f'{tag}_recall_contains@{k}']=bool(contains[:k].any())
   o[f'{tag}_oracle_err@{k}']=float(mean_err[:k].min())
  # GT-region renormalised mean: region whose members come closest to T
  j=int(np.argmin([d[z['members']].min() for z in R]))
  o[tag+'_gt_region_rank']=j+1 if d[R[j]['members']].min()<=HIT else None
  o[tag+'_gt_region_mean_err']=float(mean_err[j])
 return o

def run(cfg,selection):
 res=load(cfg.run/'result.json');ck=Path(res['selections'][selection]['checkpoint'])
 c=torch.load(ck,map_location='cpu',weights_only=False);assert sha(ck)==res['selections'][selection]['checkpoint_sha256']
 model,_=build(cfg.spec,cfg.seed);model.load_state_dict(c['state_dict']);model.to(DEV).eval()
 test=data.Dataset(cfg,'test',labels=False);active=test.usable_indices()
 if LIMIT:active=active[:LIMIT]
 labels={r['sample_id']:r for r in read_jsonl(ds.V2/'evaluation_only.jsonl')} if cfg.dataset=='MVGT' else None
 stored={json.loads(l)['sample_id']:json.loads(l) for l in open(cfg.run/f'evaluation_{selection}/predictions_global_mean.jsonl')}
 out=OUT/cfg.dataset/cfg.fold/f'seed{cfg.seed}'/selection;out.mkdir(parents=True,exist_ok=True)
 recs=[];maxdev=0.;arrays={}
 with torch.inference_mode():
  for s in range(0,len(active),8):
   ix=active[s:s+8];x,_,ids=test.batch(ix,DEV);p=model(x);G=decode_prediction(p,x,'global_mean')['gaze_xyz_m'].cpu().numpy()
   for j,i in enumerate(ix):
    row=test.rows[i];sid=row['sample_id']
    if cfg.dataset=='MVGT':T=ds.valid_point(labels.get(sid,{}).get('target_3d',{}))
    else:T=np.asarray(row['target_cm'],float)
    m=x['query_mask'][j].cpu().numpy();X=x['query_xyz_m'][j].cpu().numpy()[m].astype(float);P=p['probabilities'][j].cpu().numpy()[m].astype(float)
    arrays[sid.replace('/','__')]=np.c_[X,P].astype(np.float32)
    if T is None:continue
    o=dict(sample_id=sid,**sample_metrics(X,P,np.asarray(T,float),G[j].astype(float)))
    ref=stored[sid]['distance_3d_cm'];maxdev=max(maxdev,abs(ref-o['err']));recs.append(o)
 # CPU vs GPU float32 reorder: observed max 0.03 cm on Commons; 0.5 cm still catches wrong checkpoint/inputs
 assert maxdev<0.5,f'global_mean mismatch {maxdev}'
 if LIMIT:print('SMOKE',len(recs),maxdev,recs[0]['err'],recs[0]['r25_recall_contains@4']);return
 np.savez_compressed(out/'candidates_xyzp.npz',**arrays)
 with open(out/'per_sample.jsonl','w') as f:
  for o in recs:f.write(json.dumps(o)+'\n')
 write(out/'meta.json',dict(config=cfg.__dict__,selection=selection,checkpoint=str(ck),checkpoint_sha256=sha(ck),epoch=c['epoch'],
   n_with_target=len(recs),max_abs_dev_vs_stored_cm=maxdev,created_utc=now(),radii_cm=RADII,hit_cm=HIT,kmax=KMAX))
 print(cfg,selection,len(recs),'maxdev',maxdev,flush=True)

def main():
 jobs=[('MVGT',f) for f in ['Commons','Kitchen','Lab','Shop']]+[('GFIE','official')]
 for d,f in jobs:
  for s in [42,43]:
   for sel in ['best_loss','best_3d']:
    cfg=Config(d,f,'B0',s)
    if (OUT/d/f/f'seed{s}'/sel/'meta.json').exists():continue
    run(cfg,sel)
if __name__=='__main__':main()
