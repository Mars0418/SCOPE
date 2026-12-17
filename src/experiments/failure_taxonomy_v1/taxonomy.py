"""Failure taxonomy of the no-noise C0400 four-fold baseline (val-loss checkpoints, seeds 42/43)."""
import json,numpy as np,collections
from pathlib import Path
R=Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project/outputs');B=R/'gaze_visibility_count_v1';OUT=R/'failure_taxonomy_v1';OUT.mkdir(exist_ok=True)
DA={json.loads(l)['sid']:json.loads(l) for l in open(R/'direction_posterior_da_v1/per_sample.jsonl')}
EV={json.loads(l)['sample_id']:json.loads(l) for l in open(R/'egoview_validation_v1/per_sample.jsonl')}
u=lambda v:v/np.linalg.norm(v);ang=lambda a,b:float(np.degrees(np.arccos(np.clip(u(a)@u(b),-1,1))))
recs=[]
for f in ['Commons','Kitchen','Lab','Shop']:
  for s in [42,43]:
    d=B/f/f'seed{s}'/'C0400'/'evaluation'
    A={json.loads(l)['sample_id']:json.loads(l) for l in open(d/'predictions_argmax.jsonl')}
    for l in open(d/'predictions_global_mean.jsonl'):
      p=json.loads(l)
      if p.get('status')!='predicted' or p.get('distance_3d') is None:continue
      sid=p['sample_id'];z=np.load(d/'probabilities'/(sid.replace('/','__')+'.npz'));X=z['points'];P=z['probabilities']
      G=np.array(p['gaze_xyz']);E=np.array(p['estimated_eye_xyz'])
      ev=EV.get(sid,{});T=None
      # recover GT target from error geometry via DA/egoview not stored -> use mean_target_error from diagnostics instead
      recs.append(dict(sid=sid,fold=f,seed=s,err=p['distance_3d'],argmax_err=A[sid]['distance_3d'],X=X,P=P,G=G,E=E))
# need GT target: load evaluation_only labels
import sys;sys.path.insert(0,'/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project/src')
from cvgte import factorial_train as ft
from cvgte.training import read_jsonl
L={r['sample_id']:r for r in read_jsonl(ft.ds.V2/'evaluation_only.jsonl')}
out=[]
for r in recs:
  T=np.array(L[r['sid']]['target_3d']['xyz_m']);X,P,G,E=r['X'],r['P'],r['G'],r['E'];ev=EV.get(r['sid'],{})
  dX=np.linalg.norm(X-T,axis=1);near=float(dX.min());mass25=float(P[dX<25].sum());mass50=float(P[dX<50].sum())
  air=float(np.linalg.norm(X-G,axis=1).min())
  da=DA.get(r['sid'],{});init=da.get('W1',{}).get('err');nf=da.get('n_facing')
  fin=ang(G-E,T-E);rad=float(np.linalg.norm(G-E)-np.linalg.norm(T-E))
  # top-2 modes: cluster candidates within 25cm of argmax, mass of best cluster vs best other cluster
  k=int(P.argmax());c1=np.linalg.norm(X-X[k],axis=1)<25;m1=float(P[c1].sum())
  rest=np.where(~c1)[0];m2=0.
  if len(rest):k2=rest[P[rest].argmax()];c2=(np.linalg.norm(X-X[k2],axis=1)<25)&~c1;m2=float(P[c2].sum())
  if near>25:lab='candidate_miss'
  elif init is not None and init>20:lab='initial_direction_bad(>20deg)'
  elif air>25 and r['argmax_err']<r['err']:lab='mean_hedged_into_air'
  elif fin<10 and abs(rad)>75:lab='wrong_depth_same_ray'
  else:lab='wrong_object'
  out.append(dict(sid=r['sid'],fold=r['fold'],seed=r['seed'],err=r['err'],argmax_err=r['argmax_err'],nearest_candidate_cm=near,mass_within25=mass25,mass_within50=mass50,
     mean_to_surface_cm=air,init_dir_err=init,final_dir_err=fin,radial_err=rad,n_facing=nf,gt_surface_cm=ev.get('T_nearest_surface_cm'),top_mode_mass=m1,second_mode_mass=m2,label=lab))
with open(OUT/'per_sample.jsonl','w') as f:
  for o in out:f.write(json.dumps(o)+'\n')
E=np.array([o['err'] for o in out])
def show(sel,name):
  sub=[o for o in out if sel(o)];n=len(sub);tot=sum(o['err'] for o in sub)
  print(f'== {name}: n={n} ({100*n/len(out):.0f}% of samples, {100*tot/E.sum():.0f}% of total error)')
  c=collections.Counter(o['label'] for o in sub)
  for k,v in c.most_common():
    ss=[o for o in sub if o['label']==k];print(f'   {k:32s} {v:4d} ({100*v/n:.0f}%)  err share {100*sum(o["err"] for o in ss)/tot:.0f}%')
  for key in ['init_dir_err','final_dir_err','nearest_candidate_cm','mass_within25','top_mode_mass','second_mode_mass','argmax_err','gt_surface_cm']:
    v=[o[key] for o in sub if o[key] is not None];print(f'   median {key}: {np.median(v):.2f}')
  nf=collections.Counter(min(o['n_facing'],3) for o in sub if o['n_facing'] is not None);print('   n_facing views:',dict(sorted(nf.items())))
  print('   by scene:',dict(collections.Counter(o['fold'] for o in sub)))
show(lambda o:o['err']>100,'err>100cm');show(lambda o:50<o['err']<=100,'50<err<=100');show(lambda o:o['err']<=50,'err<=50')
print('overall mean %.1f, argmax mean %.1f'%(E.mean(),np.mean([o['argmax_err'] for o in out])))
