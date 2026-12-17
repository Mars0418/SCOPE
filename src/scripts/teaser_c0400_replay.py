from pathlib import Path
import sys,json,time,hashlib,numpy as np,torch,gc
R=Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project');sys.path.insert(0,str(R/'src'))
from experiments.c0400_ablation_v1 import data
from experiments.c0400_ablation_v1.common import Config
from experiments.c0400_ablation_v1.model import build
torch.set_num_threads(4);torch.set_num_interop_threads(1)
OUT=R/'outputs/teaser_c0400_cases_v1';cases=json.loads((OUT/'shortlist.json').read_text());catalog=json.loads((OUT/'catalog.json').read_text())
extra=['Lab/03_31/0012','Lab/04_03_02/0009','Kitchen/07_12_01/0052','Kitchen/07_14_01/0045']
for sid in extra:
 if sid not in {e['sample_id'] for e in cases}:
  e=next(e for e in catalog if e['sample_id']==sid);e['selection_reason']='accurate_and_corrected';cases.append(e)
cases.sort(key=lambda e:(e['dataset']!='MVGT',['Commons','Kitchen','Lab','Shop','official'].index(e['fold']),-e['gain_input_deg']))
def angle(a,b):
 a=np.asarray(a,float);b=np.asarray(b,float)
 return float(np.degrees(np.arccos(np.clip(a@b/(np.linalg.norm(a)*np.linalg.norm(b)),-1,1))))
current=None;model=None;td=None
for n,e in enumerate(cases,1):
 e['case_id']=f"M{sum(x['dataset']=='MVGT' for x in cases[:n]):02}" if e['dataset']=='MVGT' else f"G{sum(x['dataset']=='GFIE' for x in cases[:n]):02}"
 code=e['case_id']+'_'+e['sample_id'].replace('/','_');e['folder']=code
 d=OUT/'cases'/code;d.mkdir(parents=True,exist_ok=True)
 ck=e['checkpoint'];t0=time.time()
 if current!=ck:
  if model is not None:del model;gc.collect()
  c=torch.load(ck,map_location='cpu',weights_only=False);cfg=Config(e['dataset'],e['fold'],'B0',42)
  model,args=build(cfg.spec,42);model.load_state_dict(c['state_dict'],strict=True);model.eval()
  td=data.Dataset(cfg,'test',labels=False);indices={r['sample_id']:i for i,r in enumerate(td.rows)}
  current=ck
 ix=indices[e['sample_id']];x,_,ids=td.batch([ix],'cpu')
 with torch.inference_mode():p=model(x)
 P=p['gaze_xyz_m'][0].numpy();E=np.asarray(e['eye_input_cm']);Er=np.asarray(e['eye_reference_cm']);T=np.asarray(e['target_cm']);d0=np.asarray(e['initial_direction']);aux=p['auxiliary_direction'][0].numpy()
 delta=float(np.linalg.norm(P-np.asarray(e['prediction_cm'])))
 assert delta<.05, (e['sample_id'],delta)
 mask=x['query_mask'][0].numpy().astype(bool);pts=x['query_xyz_m'][0].numpy()[mask];prob=p['probabilities'][0].numpy()[mask]
 diag=dict(replay_xyz_difference_cm=delta,auxiliary_direction=aux.tolist(),auxiliary_input_angle_deg=angle(aux,T-E),auxiliary_reference_angle_deg=angle(aux,T-Er),auxiliary_rotation_from_initial_deg=angle(aux,d0),point_direction_rotation_deg=angle(P-E,d0),auxiliary_to_point_direction_deg=angle(aux,P-E),nearest_candidate_to_gt_cm=float(np.linalg.norm(pts-T,axis=1).min()),prediction_to_candidate_cm=float(np.linalg.norm(pts-P,axis=1).min()),candidate_count=len(pts),model_prob_sum=float(prob.sum()))
 e.update(diag)
 arrays=dict(points_cm=pts,probabilities=prob,initial_direction=d0,auxiliary_direction=aux,eye_input_cm=E,eye_reference_cm=Er,target_cm=T,prediction_cm=P,interaction_attention=p['interaction_attention'][0].numpy()[:,mask],view_attention=p['view_attention'][0].numpy()[:,mask],occlusion_weight=p['occlusion_weight'][0].numpy()[:,mask],projected_uv=p['uv'][0].numpy()[:,mask],valid=p['valid'][0].numpy()[:,mask])
 np.savez_compressed(d/'model_replay.npz',**arrays)
 (d/'case.json').write_text(json.dumps(e,ensure_ascii=False,indent=2))
 print(n,len(cases),e['case_id'],e['sample_id'],f"3D {e['distance_cm']:.2f}; angle {e['initial_input_deg']:.2f} -> point {e['final_input_deg']:.2f} / head {diag['auxiliary_input_angle_deg']:.2f}; replay {delta:.6f} cm; {time.time()-t0:.1f}s",flush=True)
 del p,x;data.npz.cache_clear()
 if hasattr(data.fi.cached,'cache_clear'):data.fi.cached.cache_clear()
 if hasattr(data.ft.ss.store,'cache_clear'):data.ft.ss.store.cache_clear()
 gc.collect()
(OUT/'cases.json').write_text(json.dumps(cases,ensure_ascii=False,indent=2))
print('DONE',len(cases),flush=True)
