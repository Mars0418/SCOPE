import json,datetime,sys
from collections import Counter
import numpy as np
from common import *
OUT.mkdir(parents=True,exist_ok=True)
input_only='--input-only' in sys.argv
if not input_only:assert WEIGHT.exists(),WEIGHT
labels_path=ROOT/'outputs/mvgt_preprocessed_full_v2/evaluation_only.jsonl'
# Read labels ONLY to audit which pre-existing baseline test IDs have valid references.
labels={r['sample_id']:r for r in readl(labels_path)}
inputs=[];eligibility=[];hashes={str(labels_path):sha(labels_path)}
annotation_cache={}
expected={'Commons':501,'Kitchen':510,'Lab':441,'Shop':318}
for fold in FOLDS:
 mp=ROOT/'outputs/direction_swap_v1'/fold/'manifest.jsonl'
 hashes[str(mp)]=sha(mp)
 rows={r['sample_id']:r for r in readl(mp) if r['split']=='test'}
 base={}
 for seed in [42,43]:
  p=ROOT/'outputs/mv_direction_fusion_v1/runs'/fold/'geo'/f'seed{seed}'/'predictions.jsonl'
  base[seed]={r['sid']:r for r in readl(p)};hashes[str(p)]=sha(p)
 assert set(base[42])==set(base[43]) and len(base[42])==expected[fold]
 assert set(base[42])<=set(rows)
 fold_inputs=[]
 for sid,row in rows.items():
  if sid not in base[42]:
   eligibility.append(dict(sample_id=sid,fold=fold,in_comparison=False,reason='not_in_existing_MVDir_test_predictions',target_valid=bool(labels.get(sid,{}).get('target_3d',{}).get('valid'))))
   continue
  scene,subject,frame=sid.split('/')
  ap=Path(row['views'][0]['image']).parents[5]/'Annotations'/scene/(subject+'.json')
  if str(ap) not in annotation_cache:
   annotation_cache[str(ap)]={Path(r['filename']).stem:r for r in json.loads(ap.read_text())};hashes[str(ap)]=sha(ap)
  ann=annotation_cache[str(ap)][frame]
  cp=ROOT/'outputs/mvgt_factorial_v1'/fold/'inputs'/(sid.replace('/','__')+'.npz')
  with np.load(cp) as z:E=z['eye_xyz'].astype(float);w1=unit(z['direction_world'])
  assert E.shape==(3,) and np.isfinite(E).all()
  views=[]
  for i,v in enumerate(row['views']):
   v=dict(v);a=ann.get(v['camera'],{});body=a.get('body');head=v.get('head_bbox_xyxy')
   reason=None
   if not Path(v['image']).is_file():reason='missing_image'
   elif head is None or len(head)!=4 or not np.isfinite(head).all() or head[2]<=head[0] or head[3]<=head[1]:reason='missing_or_invalid_head'
   elif body is None or len(body)!=4 or not np.isfinite(body).all() or body[2]<=0 or body[3]<=0:reason='missing_or_invalid_body'
   v.update(camera_index=i,body_bbox_xywh=body,input_status=reason or 'ok')
   if not reason:v['crop_bbox_xyxy']=crop_box(body,head)
   R=np.asarray(v['RT'])[:,:3]
   assert np.max(np.abs(R@R.T-np.eye(3)))<1e-5
   views.append(v)
  # Baseline-cache check detects coordinate or sample-ID mistakes before inference.
  target=np.asarray(labels[sid]['target_3d']['xyz_m'])
  assert abs(angle(w1,target-E)-base[42][sid]['w1_err'])<.02,(sid,'W1 mismatch')
  for seed in [42,43]:
   assert abs(angle(base[seed][sid]['dir_world'],target-E)-base[seed][sid]['err'])<.02,(sid,'MVDir mismatch')
  item=dict(sample_id=sid,fold=fold,views=views,eye_input=E.tolist(),w1_world=w1.tolist(),input_cache=str(cp))
  fold_inputs.append(item);inputs.append(item)
  eligibility.append(dict(sample_id=sid,fold=fold,in_comparison=True,usable_views=sum(v['input_status']=='ok' for v in views),reference_eye_valid=bool(labels[sid].get('eye_3d',{}).get('valid'))))
 writel(OUT/'inputs'/f'{fold}.jsonl',fold_inputs)
 hashes[str(OUT/'inputs'/f'{fold}.jsonl')]=sha(OUT/'inputs'/f'{fold}.jsonl')
writel(OUT/'eligibility.jsonl',eligibility)
if not input_only:hashes[str(WEIGHT)]=sha(WEIGHT)
protocol=dict(experiment='gafa_mvgt_v1',status='prepared',created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
 model='GAFA official gazenet_GAFA.pth, pretrained on GAFA; no MVGT fine-tuning',
 official_repository='https://github.com/kyotovision-public/dynamic-3d-gaze-from-afar',official_commit='c999927e19282e873379bd80656dc01fdee52055',
 adaptation='STATIC: one synchronized MVGT image repeated 7 times; body velocity zero; center frame output',
 temporal_limitation='MVGT events are not consecutive video frames; this is not a full dynamic GAFA benchmark',
 network='Unmodified official GazeNet; strict state_dict; FP32; eval mode; batch size 1 to avoid cross-sample dependence of official GazeModule LSTM (batch_first=False)',
 crop='Native RGB image; annotated body/head union, fixed GAFA margins top .15 bottom .05 left/right .20, square then 4:3 portrait; 256x192 bilinear; ImageNet normalization. No artificial source downsampling. Head mask from annotation.',
 coordinates='OpenCV camera x right y down z away, evidenced by official dataset-demo arrow projection and eval.py front z<=0. world = R_world_to_camera.T @ camera_direction. No GaT basis flip or crop look-at rotation.',
 fusion='Primary W1: weight=max(dot(world_direction,unit(camera_center-E_input)),0)+.15; normalized weighted sum. Equal mean retained as diagnostic. All available annotated views; no GT view choice.',
 task='3D direction angular error only; no predicted target range or 3D point',
 baseline='Existing MVDir geo seed42/43 held-out scene predictions, and cached GaT+W1; no retraining or reselection',
 cohorts='Paired common IDs separately for E_ref and E_input. E_ref is dataset triangulated reference, not independently measured eyeball truth. Four scene means weighted equally; micro also saved.',
 inference_reads_target=False,selected_counts=dict(Counter(r['fold'] for r in inputs)),test_manifest_counts=dict(Counter(r['fold'] for r in eligibility)),
 eligibility_counts=dict(Counter(v['input_status'] for r in inputs for v in r['views'])),files=hashes,
 source_hashes={str(p):sha(p) for p in list(SRC.glob('*.py'))+list((OFFICIAL/'models').glob('*.py'))})
atomic(OUT/('input_preflight.json' if input_only else 'protocol.json'),protocol)
print(json.dumps({k:protocol[k] for k in ['selected_counts','test_manifest_counts','eligibility_counts']},ensure_ascii=False),flush=True)
