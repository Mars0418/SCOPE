"""Final-point angles use MVGT triangulated reference eyes or GFIE annotation eyes."""
import numpy as np,torch
from cvgte.uniform_decode import decode_prediction
from cvgte import direction_swap_experiment as ds
from cvgte.training import read_jsonl
from .common import *
from . import data
from .model import build
METHODS=['global_mean','argmax','local_mean']
def angle(a,b):
 a=np.asarray(a,float);b=np.asarray(b,float);norm=np.linalg.norm(a)*np.linalg.norm(b)
 if norm<1e-12:return None
 return float(np.degrees(np.arccos(np.clip(a@b/norm,-1,1))))
def metric(records,key):
 v=[r[key] for r in records if r.get(key) is not None]
 return dict(n=len(v),mean=float(np.mean(v)) if v else None,median=float(np.median(v)) if v else None)
def evaluate(cfg,selection,checkpoint=None):
 ck=Path(checkpoint or cfg.run/(selection+'.pt'));c=torch.load(ck,map_location='cpu',weights_only=False)
 model,_=build(cfg.spec,cfg.seed);model.load_state_dict(c['state_dict']);model.cuda().eval()
 test=data.Dataset(cfg,'test',labels=False);active=test.usable_indices();active_set=set(active.tolist())
 labels={r['sample_id']:r for r in read_jsonl(ds.V2/'evaluation_only.jsonl')} if cfg.dataset=='MVGT' else None
 out=cfg.run/('evaluation_'+selection);out.mkdir(parents=True,exist_ok=True)
 records={k:[] for k in METHODS}
 with torch.inference_mode():
  for start in range(0,len(active),8):
   ix=active[start:start+8];x,_,ids=test.batch(ix,'cuda');p=model(x)
   assert torch.isfinite(p['gaze_xyz_m']).all() and (p['probabilities'][~x['query_mask']]==0).all()
   dec={m:decode_prediction(p,x,m) for m in METHODS}
   for j,i in enumerate(ix):
    row=test.rows[i];sid=row['sample_id']
    if cfg.dataset=='MVGT':
     lab=labels.get(sid,{});target=ds.valid_point(lab.get('target_3d',{}));eye=ds.valid_point(lab.get('eye_3d',{}))
    else:target=np.asarray(row['target_cm'],float);eye=np.asarray(row['eye_cm'],float)
    direction=x['direction_world'][j].cpu().numpy();mask=x['query_mask'][j].cpu().numpy()
    points=x['query_xyz_m'][j].cpu().numpy()[mask]
    common=dict(sample_id=sid,status='predicted',initial_angle_deg=angle(direction,target-eye) if target is not None and eye is not None else None,
       candidate_count=len(points),hard_attention_fallback_rounds=int(p['hard_attention_fallback'][j].sum()),
       nearest_candidate_to_target_cm=float(np.linalg.norm(points-target,axis=1).min()) if target is not None else None)
    for method,z in dec.items():
     xyz=z['gaze_xyz_m'][j].cpu().numpy();assert np.isfinite(xyz).all()
     records[method].append(dict(common,gaze_xyz_cm=xyz.tolist(),
       distance_3d_cm=float(np.linalg.norm(xyz-target)) if target is not None else None,
       angle_deg=angle(xyz-eye,target-eye) if target is not None and eye is not None else None,
       distance_to_candidate_set_cm=float(np.linalg.norm(points-xyz,axis=1).min())))
 failures=[dict(sample_id=r['sample_id'],status='abstained',reason=data.audit(cfg)[r['sample_id']]['reason']) for i,r in enumerate(test.rows) if i not in active_set]
 result=dict(checkpoint=str(ck),checkpoint_sha256=sha(ck),epoch=c['epoch'],test_samples=len(test.rows),predicted_samples=len(active),abstentions=len(failures),methods={})
 for method,rs in records.items():
  by={r['sample_id']:r for r in rs+failures};ordered=[by[r['sample_id']] for r in test.rows]
  p=out/f'predictions_{method}.jsonl';p.write_text(''.join(json.dumps(r)+'\n' for r in ordered))
  result['methods'][method]=dict(distance_3d=metric(rs,'distance_3d_cm'),angle=metric(rs,'angle_deg'),initial_angle=metric(rs,'initial_angle_deg'),
      candidate_count=metric(rs,'candidate_count'),hard_fallback_samples=sum(r['hard_attention_fallback_rounds']>0 for r in rs),
      nearest_candidate_to_target_cm=metric(rs,'nearest_candidate_to_target_cm'),
      distance_to_candidate_set_cm=metric(rs,'distance_to_candidate_set_cm'),predictions=str(p),predictions_sha256=sha(p))
 write(out/'metrics.json',result);del model;torch.cuda.empty_cache();return result
