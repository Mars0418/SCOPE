#!/usr/bin/env python3
"""Build EgoBody Kinect-surface labels with official recording splits, no stability filter."""
from pathlib import Path
from collections import Counter,defaultdict
from datetime import datetime,timezone
import csv,json,hashlib,math
R=Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project')
SRC=R/'outputs/egobody_device_gt_20261027'
OUT=R/'outputs/egobody_surface_official_v1'
ARCH=R/'data/egobody_full/archives'
BAD='EgoBody:recording_20211004_S19_S06_01:2323'
SPLITS=['train','val','test']
def now():return datetime.now(timezone.utc).isoformat()
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def room(s):
 for r in ['seminar_g110','seminar_d78','cnb_dlab']:
  if s.startswith(r):return r
 return s
def good3(p):return isinstance(p,list) and len(p)==3 and all(isinstance(x,(int,float)) and math.isfinite(x) for x in p)
def dist(a,b):return math.sqrt(sum((x-y)**2 for x,y in zip(a,b)))
def main():
 OUT.mkdir(exist_ok=True)
 assert not (OUT/'completed.json').exists(),'Completed dataset exists; do not overwrite'
 completion=json.loads((SRC/'completed.json').read_text())
 info={r['recording_name']:r for r in csv.DictReader((ARCH/'data_info_release.csv').open())}
 official={}
 for r in csv.DictReader((ARCH/'data_splits.csv').open()):
  assert set(r)==set(SPLITS)
  for split,rec in r.items():
   rec=rec.strip()
   if not rec:continue
   assert rec not in official
   official[rec]=split
 assert set(info)==set(official) and len(info)==125
 assert sum(int(r['end_frame'])-int(r['start_frame'])+1 for r in info.values())==219731
 policy=dict(version='egobody-surface-official-v1',created_utc=now(),
  target='Central measured-Kinect-depth surface intersection from current device eye proxy and original gaze direction',
  eye_source='same-row HoloLens head-pose translation, transformed by holo_to_kinect12',
  direction='Original HoloLens-world gaze direction rotated to master Kinect; no extra head rotation',
  geometry_source='Fresh device-eye ray intersections already computed from synchronized measured Kinect depth; no Pi3X or HoloLens spatial map',
  included='All source frames with a valid central surface intersection, except seminar_h52 and one prior user-confirmed wrong hand hit',
  excluded_scene='seminar_h52',manual_veto={BAD:'User-confirmed near-hand wrong hit; retain prior explicit exclusion; no recorded-point fallback'},
  stability_filter=None,gap_filter=None,require_recorded_point=False,minimum_valid_perturbation_hits=None,
  source_geometry_and_input_validity='Unchanged from egobody_device_gt_20261027 protocol; missing required inputs or central surface hit cannot receive this label',
  splits='Exact original data_splits.csv recording assignments; no reshuffle, no mixed split, no leave-one-room-out',
  temporal_subsampling=False,stride=1,noise='none',noise_sigma_fraction=0,
  coordinate_frame='master_Kinect_RGB_per_recording',unit='m',
  sample_unit='One synchronized frame with all available calibrated external Kinect views; egocentric view is not model input',
  head_box='Future input convention: device projection, 30cm x 30cm, device point at normalized (0.5,0.4); no old eye cache reuse',
  training='Not started; manifests and label/split checks only; no claim of new feature/candidate cache completion',
  sources={str(p.relative_to(R)):sha(p) for p in [ARCH/'data_splits.csv',ARCH/'data_info_release.csv',SRC/'protocol.json',SRC/'completed.json']},
  source_all_frames_sha256=completion['outputs']['all_frames.jsonl'])
 dump(OUT/'protocol.json',policy)
 review={'case_id':BAD,'status':'excluded','reason':'user_confirmed_surface_hits_near_hand_incorrect','user_review_date':'2026-10-27'}
 dump(OUT/'manual_exclusions.json',[review])
 bysplit={s:Counter() for s in SPLITS};perroom=defaultdict(lambda:Counter());records=defaultdict(Counter)
 seen=set();seenrec=Counter();keptsets={s:set() for s in SPLITS};keptrec={s:set() for s in SPLITS};seenframes=defaultdict(set)
 diag=Counter();source_hash=hashlib.sha256();surface_all=0
 paths={s:OUT/f'{s}.jsonl' for s in SPLITS};paths['manifest']=OUT/'manifest.jsonl';paths['audit']=OUT/'audit.jsonl'
 handles={k:p.with_suffix('.jsonl.tmp').open('w') for k,p in paths.items()}
 for key,path in paths.items():assert not path.exists(),str(path)
 try:
  with (SRC/'all_frames.jsonl').open('rb') as f:
   for raw in f:
    source_hash.update(raw);r=json.loads(raw)
    cid=r['case_id'];rec=r['recording'];frame=r['frame'];sp=official[rec];meta=info[rec]
    assert cid not in seen and r['split']==sp
    assert r['scene']==meta['scene_name'] and int(meta['start_frame'])<=frame<=int(meta['end_frame'])
    seen.add(cid);seenrec[rec]+=1;seenframes[rec].add(frame)
    rm=room(r['scene']);c=bysplit[sp];c['official_frames']+=1;records[rec]['source_frames']+=1
    surface=r.get('recovered_point_master_m');has=surface is not None
    if has:
     assert good3(surface) and good3(r['eye_device_master_m']) and good3(r['ray_unit_master'])
     assert math.isfinite(r['recovered_distance_m']) and r['recovered_distance_m']>0
     assert abs(dist(r['ray_unit_master'],[0,0,0])-1)<1e-7
     assert dist(surface,[a+b*r['recovered_distance_m'] for a,b in zip(r['eye_device_master_m'],r['ray_unit_master'])])<1e-7
     surface_all+=1
    if rm=='seminar_h52':
     reason='excluded_scene_seminar_h52';c['excluded_h52_frames']+=1
    else:
     c['noh52_frames']+=1
     if has:
      c['surface_before_manual']+=1
      reason='manual_confirmed_wrong_hand_hit' if cid==BAD else None
     else:reason='missing_required_input' if r.get('category','missing_input')=='missing_input' else 'no_central_surface_intersection'
    if reason is not None:
     c[reason]+=1;records[rec][reason]+=1
    else:
     c['kept']+=1;keptsets[sp].add(cid);keptrec[sp].add(rec);records[rec]['kept']+=1;perroom[rm][sp]+=1
     n=r['valid_perturbation_hits'];j=r['jump_count']
     diag['valid_hits_'+str(n)]+=1
     diag['would_fail_third']+=3*j>n;diag['would_fail_half']+=2*j>n
     if r.get('recorded_surface_gap_m') is not None:diag['gap_ge10cm']+=r['recorded_surface_gap_m']>=.1
     diag['source_'+r['category']]+=1
     c['zero_valid_perturbation_hits']+=n==0
     label=dict(sample_id=cid,case_id=cid,recording=rec,scene=r['scene'],room=rm,frame=frame,
       split=sp,source_official_split=sp,coordinate_frame=r['coordinate_frame'],unit='m',
       eye_source=r['eye_source'],eye_master_m=r['eye_device_master_m'],eye_device_master_m=r['eye_device_master_m'],
       ray_unit_master=r['ray_unit_master'],gaze_gt_master_m=surface,target_xyz_m=surface,
       gaze_gt_source='device_ray_synchronized_measured_Kinect_surface',target_valid=True,
       recovered_distance_m=r['recovered_distance_m'],first_hit_support_cameras=r['first_hit_support_cameras'],
       exo_rgb_members=r['exo_rgb_members'],exo_depth_members=r['exo_depth_members'],
       ego_timestamp_100ns=r['ego_timestamp_100ns'],gaze_timestamp_100ns=r['gaze_timestamp_100ns'],
       gaze_rgb_delta_ms=r['gaze_rgb_delta_ms'],protocol_version=policy['version'],noise='none',
       diagnostics_only=dict(source_category=r['category'],valid_perturbation_hits=n,jump_count=j,
          stability_evidence=r['stability_evidence'],recorded_surface_gap_m=r.get('recorded_surface_gap_m'),
          recorded_point_master_m=r.get('recorded_point_master_m'),old_gaze_origin_master_m=r.get('old_gaze_origin_master_m')))
     line=json.dumps(label,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n'
     handles[sp].write(line);handles['manifest'].write(line)
    audit=dict(sample_id=cid,recording=rec,scene=r['scene'],frame=frame,official_split=sp,surface_exists=has,kept=reason is None,exclusion_reason=reason,source_category=r.get('category','missing_input'))
    handles['audit'].write(json.dumps(audit,ensure_ascii=False,separators=(',',':'))+'\n')
 finally:
  for f in handles.values():f.close()
 assert len(seen)==219731 and len(seenrec)==125 and surface_all==134109
 assert source_hash.hexdigest()==completion['outputs']['all_frames.jsonl']
 for rec,meta in info.items():
  assert seenrec[rec]==len(seenframes[rec])==int(meta['end_frame'])-int(meta['start_frame'])+1
 for a in SPLITS:
  for b in SPLITS:
   if a!=b:assert not (keptsets[a]&keptsets[b]) and not (keptrec[a]&keptrec[b])
 assert sum(x['surface_before_manual'] for x in bysplit.values())==124758
 assert sum(x['manual_confirmed_wrong_hand_hit'] for x in bysplit.values())==1
 assert sum(x['kept'] for x in bysplit.values())==124757
 for s,c in bysplit.items():
  assert c['noh52_frames']==c['surface_before_manual']+c['missing_required_input']+c['no_central_surface_intersection']
  c['recordings_kept']=len(keptrec[s]);c['recordings_official']=sum(v==s for v in official.values())
  assert c['kept']==len(keptsets[s])
 for key,path in paths.items():path.with_suffix('.jsonl.tmp').replace(path)
 summary=dict(status='complete',created_utc=now(),policy_version=policy['version'],
  original_official_frames=219731,original_recordings=125,all_scene_surface_points=surface_all,
  no_h52_frames=sum(c['noh52_frames'] for c in bysplit.values()),
  no_h52_surface_before_manual=124758,manual_exclusions=1,selected_samples=124757,
  by_split={s:dict(c) for s,c in bysplit.items()},per_room={rm:dict(c,total=sum(c.values())) for rm,c in sorted(perroom.items())},
  per_recording={rec:dict(c,official_split=official[rec],scene=info[rec]['scene_name']) for rec,c in sorted(records.items())},
  diagnostic_not_filter=dict(diag),
  verification=dict(source_sha256=source_hash.hexdigest(),official_split_matches_all_source_rows=True,
    every_official_frame_once=True,recording_overlap=0,sample_overlap=0,all_targets_match_device_eye_ray=True,
    stability_filter_applied=False,gap_filter_applied=False),
  manifest_paths={k:str(p) for k,p in paths.items()},training_started=False)
 dump(OUT/'summary.json',summary)
 dump(OUT/'completed.json',dict(status='complete',completed_utc=now(),selected_samples=124757,
  by_split={s:c['kept'] for s,c in bysplit.items()},script_sha256=sha(Path(__file__)),
  outputs={p.name:sha(p) for p in list(paths.values())+[OUT/'protocol.json',OUT/'summary.json',OUT/'manual_exclusions.json']}))
 print(json.dumps({k:v for k,v in summary.items() if k!='per_recording'},ensure_ascii=False),flush=True)
if __name__=='__main__':main()
