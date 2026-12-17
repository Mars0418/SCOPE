from pathlib import Path
import json,sys,numpy as np,csv,hashlib
R=Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project');sys.path.insert(0,str(R/'src'))
from experiments.c0400_ablation_v1 import data
from experiments.c0400_ablation_v1.common import Config
from cvgte import direction_swap_experiment as ds
from cvgte.training import read_jsonl
from experiments.gfie_c0400_v1 import common as gf
import cv2
OUT=R/'outputs/teaser_c0400_cases_v1';OUT.mkdir(exist_ok=True)
labs={r['sample_id']:r for r in read_jsonl(ds.V2/'evaluation_only.jsonl')}
def angle(a,b):
 a=np.asarray(a,float);b=np.asarray(b,float);return float(np.degrees(np.arccos(np.clip(a@b/(np.linalg.norm(a)*np.linalg.norm(b)),-1,1))))
def project(p,v):
 p=np.asarray(p,float).reshape(-1,3);K=np.asarray(v['K'],float);RT=np.asarray(v.get('RT',np.c_[np.eye(3),np.zeros(3)]),float)
 cam=p@RT[:,:3].T+RT[:,3];z=cam[:,2]
 pix,_=cv2.projectPoints(cam,np.zeros(3),np.zeros(3),K,np.asarray(v.get('distortion',[]),float))
 return pix.reshape(-1,2),z
catalog=[];valid_groups=[]
for dataset,folds in [('MVGT',['Commons','Kitchen','Lab','Shop']),('GFIE',['official'])]:
 for fold in folds:
  cfg=Config(dataset,fold,'B0',42);rs={r['sample_id']:r for r in data.rows(dataset,fold) if r['split']=='test'}
  group=[]
  pred=cfg.run/'evaluation_best_3d/predictions_global_mean.jsonl';meta=json.loads((pred.parent/'metrics.json').read_text())
  alternatives={}
  for seed in [42,43]:
   for sel in ['best_3d','best_loss']:
    p=Config(dataset,fold,'B0',seed).run/f'evaluation_{sel}/predictions_global_mean.jsonl'
    if p.exists():alternatives[f'seed{seed}_{sel}']={x['sample_id']:x for x in read_jsonl(p)}
  for rec in read_jsonl(pred):
   if rec.get('status')!='predicted' or rec.get('angle_deg') is None:continue
   sid=rec['sample_id'];row=rs[sid];c=data.condition(cfg,row)
   if dataset=='MVGT':
    lab=labs[sid];T=ds.valid_point(lab.get('target_3d',{}));Eref=ds.valid_point(lab.get('eye_3d',{}));views=row['views'];vlabels={v['camera']:v for v in lab['views']}
   else:
    T=np.array(row['target_cm'],float);Eref=np.array(row['eye_cm'],float);views=[gf.view0(row)];views[0]['RT']=np.c_[np.eye(3),np.zeros(3)].tolist()
    vlabels={'Kinect':{'gaze_xy_px':row['gaze_uv'],'visibility':'true','distance_2d_valid':True,'face_visibility':1}}
   if T is None or Eref is None:continue
   E=np.asarray(c['eye_xyz'],float);d=np.asarray(c['direction_world'],float);P=np.array(rec['gaze_xyz_cm'])
   ar0=angle(d,T-Eref);ar1=angle(P-Eref,T-Eref);ai0=angle(d,T-E);ai1=angle(P-E,T-E)
   assert abs(ar0-rec['initial_angle_deg'])<.002 and abs(ar1-rec['angle_deg'])<.002
   length=np.linalg.norm(P-E);iv=[]
   for v in views:
    uv,z=project(np.array([E,T,P,E+d*length]),v);w,h=v['width'],v['height'];lab=vlabels.get(v['camera'],{})
    inframe=(z>0)&(uv[:,0]>0)&(uv[:,0]<w)&(uv[:,1]>0)&(uv[:,1]<h)
    labxy=lab.get('gaze_xy_px');reproj=float(np.linalg.norm(uv[1]-np.array(labxy))) if labxy else None
    useful=bool(inframe[:3].all() and v.get('head_bbox_xyxy') and lab.get('visibility')=='true' and Path(v['image']).is_file())
    iv.append(dict(useful=useful,face_visibility=lab.get('face_visibility'),gt_reprojection_px=reproj,arrow_separation_px=float(np.linalg.norm(uv[2]-uv[3])),head_target_px=float(np.linalg.norm(uv[0]-uv[1])),**v,gt_annotation_xy=labxy))
   e=dict(dataset=dataset,fold=fold,sample_id=sid,seed=42,selection='best_3d',decoder='global_mean',checkpoint=meta['checkpoint'],checkpoint_sha256=meta['checkpoint_sha256'],epoch=meta['epoch'],prediction_source=str(pred),prediction_file_sha256=hashlib.sha256(pred.read_bytes()).hexdigest(),distance_cm=float(np.linalg.norm(P-T)),initial_ref_deg=ar0,final_ref_deg=ar1,gain_ref_deg=ar0-ar1,initial_input_deg=ai0,final_input_deg=ai1,gain_input_deg=ai0-ai1,eye_input_cm=E.tolist(),eye_reference_cm=np.asarray(Eref).tolist(),target_cm=np.asarray(T).tolist(),prediction_cm=P.tolist(),initial_direction=d.tolist(),eye_target_cm=float(np.linalg.norm(T-E)),views=iv,row=row,other_predictions={k:v.get(sid) for k,v in alternatives.items()})
   e['useful_views']=sum(v['useful'] for v in iv);e['large_projected_correction_views']=sum(v['useful'] and v['arrow_separation_px']>100 for v in iv)
   group.append(e);catalog.append(e)
  eligible=[e for e in group if e['useful_views']>=(2 if dataset=='MVGT' else 1) and e['eye_target_cm']>30 and e['initial_input_deg']<80 and e['gain_input_deg']>0]
  ranked=sorted(eligible,key=lambda e:(e['distance_cm']>30,e['final_input_deg']>8,-e['gain_input_deg'],e['distance_cm']))
  print('\nGROUP',dataset,fold,'valid',len(group),'eligible',len(eligible),'good+gain',sum(e['distance_cm']<25 and e['gain_input_deg']>7 for e in eligible))
  for e in ranked[:12]:print(e['sample_id'],f"3D={e['distance_cm']:.2f}cm input={e['initial_input_deg']:.2f}->{e['final_input_deg']:.2f} ref={e['initial_ref_deg']:.2f}->{e['final_ref_deg']:.2f} views={e['useful_views']}")
  picked=[];identities=set()
  for e in ranked:
   if e['distance_cm']>(35 if dataset=='MVGT' else 20) or e['final_input_deg']>10:continue
   identity=e['row'].get('subject',e['row'].get('scene'))
   if identity in identities:continue
   picked.append(e);identities.add(identity)
   if len(picked)>=(3 if dataset=='MVGT' else 5):break
  accurate=sorted(eligible,key=lambda e:e['distance_cm'])
  for e in accurate:
   if e['sample_id'] not in {x['sample_id'] for x in picked} and e['row'].get('subject',e['row'].get('scene')) not in identities:
    picked.append(e);break
  for e in picked:e['selection_reason']='large_direction_improvement' if e in picked[:-1] else 'accurate_localization'
  valid_groups.extend(picked)
(OUT/'catalog.json').write_text(json.dumps(catalog,ensure_ascii=False))
(OUT/'shortlist.json').write_text(json.dumps(valid_groups,ensure_ascii=False,indent=2))
(OUT/'protocol.json').write_text(json.dumps(dict(model='C0400 B0',direction_loss_lambda=10,primary_seed=42,primary_checkpoint='best_3d',decoder='global_mean',source_dataset_protocol='MVGT leave-one-scene-out; GFIE legacy official split stride 4/2/2',sampling='Original WSE400 surface candidates, not later ray-surface intersection sampler',angle_display='Arrows originate at model input eye; both input-eye and reference-eye metrics recorded',selection='Qualitative successful cases selected post hoc on test labels. No aggregate claim or checkpoint selection on test.',derived_outputs_only=True),indent=2))
print('SELECTED',len(valid_groups))
