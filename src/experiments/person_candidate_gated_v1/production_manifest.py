"""Freeze exact source splits and label contracts before submitting training."""
import json,collections,datetime
from pathlib import Path
import numpy as np
from .production_data import ROOT,OUT,FOLDS,save_json,sha,rows_path

def write_rows(dataset,fold,values):
 p=rows_path(dataset,fold);p.parent.mkdir(parents=True,exist_ok=True)
 text=''.join(json.dumps(v,ensure_ascii=False,separators=(',',':'))+'\n' for v in values)
 if p.exists() and p.read_text()!=text:raise RuntimeError('Existing experiment manifest differs; new run required')
 p.write_text(text)
 return dict(path=str(p),sha256=sha(p),counts=dict(collections.Counter(v['split'] for v in values)),samples=len(values))

def main():
 from cvgte import direction_swap_experiment as ds,factorial_train as ft
 from experiments.c0500_ray_v1.data import mvgt_eval_labels
 from experiments.c0500_ray_v1 import gfie
 result={};ev=mvgt_eval_labels()
 for fold in FOLDS:
  values=ds.rows_for(fold);labs=ft.supervision_labels(fold,[r for r in values if r['split']!='test'])
  for r in values:
   if r['split']=='test':
    y=ev[r['sample_id']];t=ds.valid_point(y.get('target_3d',{}));valid=t is not None
    io=[v['in_frame_label'] for v in y['views']]
    label=dict(target_xyz_cm=list(map(float,t)) if valid else [0.,0.,0.],target_valid=valid,
       inout=[float(v) if v is not None else 0. for v in io],inout_valid=[v is not None for v in io])
   else:
    y=labs[r['sample_id']];valid=bool(y['target_valid'])
    label=dict(target_xyz_cm=y['target_xyz'] if valid else [0.,0.,0.],target_valid=valid,inout=y['inout'],inout_valid=y['inout_valid'])
   r['supervision']=label
  result['MVGT/'+fold]=write_rows('MVGT',fold,values)
 values=[dict(r) for r in gfie.rows()]
 for r in values:r['supervision']=dict(target_xyz_cm=r['target_cm'],target_valid=True,inout=[1.]+[0.]*5,inout_valid=[False]*6)
 result['GFIE/official']=write_rows('GFIE','official',values)
 assert result['GFIE/official']['counts']==dict(train=59217,val=6281,test=6281)
 # A different task publishes the user's new split. Never fall back to old official split.
 from experiments.egobody_storage_v1.dataset import rows,DATA
 expected=dict(train=76117,val=17058,test=31582);values=[];wearers={s:set() for s in expected};recs={s:set() for s in expected};rooms={s:set() for s in expected}
 import re
 for split in expected:
  n=0
  for r in rows(split):
   n+=1;wearer=re.fullmatch(r'recording_\d+_(S\d+)_(S\d+)_\d+',r['recording']).group(1)
   wearers[split].add(wearer);recs[split].add(r['recording'])
   room=next((q for q in ['seminar_g110','seminar_d78','cnb_dlab'] if r['scene'].startswith(q)),r['scene']);rooms[split].add(room)
   vis={k:dict(image_wh_px=v['image_wh_px'],head=dict(input_valid=v['head']['input_valid'],bbox_undistorted_xyxy_px=v['head']['bbox_undistorted_xyxy_px'])) for k,v in r['views'].items()}
   cams=['master','sub_1','sub_2','sub_3','sub_4'];io=[0.]*6;iv=[False]*6
   for name,v in r['views'].items():j=cams.index(name);io[j]=float(v['target_inout']);iv[j]=True
   item={k:r[k] for k in ['sample_id','recording','scene','frame','split','eye_source','eye_device_master_m','exo_rgb_members','exo_depth_members','visibility_rule_version']}
   item.update(views=vis,room=room,supervision=dict(target_xyz_cm=(np.asarray(r['target_xyz_m'])*100).tolist(),target_valid=bool(r['target_valid']),inout=io,inout_valid=iv))
   values.append(item)
  assert n==expected[split],('New EgoBody split not published',split,n,expected[split])
 assert not wearers['test']&(wearers['train']|wearers['val'])
 assert all(len(x)==10 for x in rooms.values())
 assert not (recs['train']&recs['val'] or recs['train']&recs['test'] or recs['val']&recs['test'])
 result['EgoBody/wearer10']=write_rows('EgoBody','wearer10',values)
 result['EgoBody/wearer10'].update(test_wearer_overlap=0,rooms={s:len(x) for s,x in rooms.items()},recordings={s:len(x) for s,x in recs.items()},
  train_val_wearer_overlap=sorted(wearers['train']&wearers['val']),source_visibility=sha(DATA/'VISIBILITY.json'),
  source_labels={s:sha(DATA/'labels'/f'{s}.jsonl') for s in expected})
 save_json(OUT/'manifest_audit.json',dict(status='complete',datasets=result,utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
 print(json.dumps(result,indent=2))
if __name__=='__main__':main()
