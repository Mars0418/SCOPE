#!/usr/bin/env python3
"""Surface-only EgoBody GT selection with strict >1/3 perturbed-hit jumps."""
from pathlib import Path
from collections import Counter,defaultdict
from datetime import datetime,timezone
import json,math,hashlib,os
R=Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project')
I=R/'outputs/egobody_device_gt_20261027'
O=I/'surface_stable_third_v1'
BAD='EgoBody:recording_20211004_S19_S06_01:2323'
def dump(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()
def normdelta(a,b):return math.sqrt(sum((x-y)**2 for x,y in zip(a,b)))
def room(scene):
 for name in ['seminar_g110','seminar_d78','cnb_dlab']:
  if scene.startswith(name):return name
 return scene
def counters():return Counter()
def incr(c,r,surface,n,j,auto,final):
 c['official_frames']+=1;c['input_'+r.get('category','missing_input')]+=1
 if not surface:c['no_surface']+=1;return
 c['has_surface']+=1;c['surface_n'+str(n)]+=1
 if 2*j<=n:c['old_half_rule_pass']+=1
 if not auto:c['rejected_gt_one_third']+=1;return
 c['auto_pass']+=1;c['auto_pass_'+r['category']]+=1;c['auto_pass_n'+str(n)]+=1
 c['auto_pass_evidence_'+('unavailable' if n==0 else 'limited' if n<5 else 'available')]+=1
 if not final:c['manual_veto']+=1;return
 c['final_pass']+=1;c['final_'+r['category']]+=1;c['final_n'+str(n)]+=1
 c['final_evidence_'+('unavailable' if n==0 else 'limited' if n<5 else 'available')]+=1
 if n>0:c['final_positive_hits']+=1
 if n>=5:c['final_at_least5_hits']+=1
 gap=r.get('recorded_surface_gap_m')
 if gap is not None:c['final_gap_lt10cm' if gap<.1 else 'final_gap_ge10cm']+=1
def main():
 O.mkdir(exist_ok=True)
 assert not (O/'completed.json').exists(),'completed output exists; do not overwrite'
 expected=json.loads((I/'completed.json').read_text())
 selected=json.loads((I/'gap_cases/selection.json').read_text())
 review={c['row']['case_id']:dict(case_id=c['row']['case_id'],gallery_id=c['case_id'],
    assessment='surface_incorrect_hits_near_hand; recorded_correct' if c['row']['case_id']==BAD else 'surface_correct',
    source='user visual review in current conversation, 2026-10-27') for c in selected['cases']}
 policy=dict(version='egobody-surface-stable-third-20261027-v1',
  scope='All 125 recordings and 219731 official frames; counts full and no-h52 separately',
  eye='Same-row HoloLens head translation, transformed to master Kinect RGB; eye proxy',
  target='central recovered_point_master_m from new device eye and unchanged world gaze direction; synchronized measured Kinect depth nearest hit',
  require_recorded_point=False,recorded_surface_gap_filter=None,
  perturbation_angles_deg=[-2,-1,1,2],perturbation_axes=2,jump_threshold_m=.1,
  reject_condition='3 * jump_count > valid_perturbation_hits; strict >1/3; reference is central surface point',
  missing_perturbation_hits='excluded from denominator; preserve old missing-hit handling unchanged',
  zero_valid_hits='Not rejected by unchanged old handling; flagged unavailable and counted separately; not proof of stability',
  limited_valid_hits='1-4 valid hits kept when threshold passes, flagged limited; no new minimum-hit cutoff',
  manual_veto={BAD:'User confirmed near-hand surface hit is incorrect; excluded from final manifest, not replaced by recorded target'},
  training_room_exclusion='seminar_h52',new_training_split=None,noise='none',noise_sigma_fraction=0,
  source_all_frames_sha256=expected['outputs']['all_frames.jsonl'])
 dump(O/'protocol.json',policy);dump(O/'manual_review.json',review)
 stats={'all':Counter(),'noh52':Counter()};rooms=defaultdict(Counter);scenes=defaultdict(Counter);recordings=set();seen=set()
 hit_cross=Counter();case_checks=[];source_hash=hashlib.sha256()
 files={n:(O/(n+'.jsonl')).open('w') for n in ['audit','surface_gt_auto_all','surface_gt_all','surface_gt_noh52']}
 try:
  with (I/'all_frames.jsonl').open('rb') as f:
   for raw in f:
    source_hash.update(raw);r=json.loads(raw);cid=r['case_id']
    assert cid not in seen,cid
    seen.add(cid);recordings.add(r['recording'])
    s=r.get('recovered_point_master_m');surface=s is not None;n=j=0;auto=final=False
    if surface:
     assert len(s)==3 and all(math.isfinite(x) for x in s)
     assert r['category'] in ['both','surface_only'] and r['stability_reference']=='surface'
     n=r['valid_perturbation_hits'];j=r['jump_count'];pert=r['perturbation']
     actual_n=actual_j=0
     assert len(pert)==8
     for p in pert:
      pp=p['point_master_m']
      if pp is None:
       assert p['distance_to_reference_m'] is None and p['jump'] is None
       continue
      delta=normdelta(pp,s);actual_n+=1;actual_j+=delta>.1
      assert abs(delta-p['distance_to_reference_m'])<1e-8
      assert (delta>.1)==p['jump']
     assert (n,j)==(actual_n,actual_j)
     assert n+r['missing_perturbation_hits']==8 and 0<=j<=n
     target=[e+r['recovered_distance_m']*d for e,d in zip(r['eye_device_master_m'],r['ray_unit_master'])]
     assert normdelta(target,s)<1e-7
     auto=3*j<=n;final=auto and cid!=BAD;hit_cross[(n,j)]+=1
    rm=room(r['scene']);in_noh52=rm!='seminar_h52'
    for c in [stats['all'],rooms[rm],scenes[r['scene']]]+([stats['noh52']] if in_noh52 else []):incr(c,r,surface,n,j,auto,final)
    audit=dict(case_id=cid,recording=r['recording'],scene=r['scene'],room=rm,frame=r['frame'],source_category=r.get('category','missing_input'),
      surface_exists=surface,valid_hits=n if surface else None,jump_count=j if surface else None,
      threshold_rule_pass=auto,manual_veto=cid==BAD,final_all=final,final_noh52=final and in_noh52,
      rejection='no_surface' if not surface else 'jump_fraction_gt_one_third' if not auto else 'manual_confirmed_wrong_hand_hit' if cid==BAD else None,
      stability_evidence=r.get('stability_evidence') if surface else None)
    files['audit'].write(json.dumps(audit,ensure_ascii=False,separators=(',',':'))+'\n')
    if auto:
     # Fresh schema: do not inherit old recorded-point keep flags, rejection reasons or targets.
     out=dict(case_id=cid,recording=r['recording'],scene=r['scene'],room=rm,frame=r['frame'],
      coordinate_frame=r['coordinate_frame'],unit='m',eye_source=r['eye_source'],eye_master_m=r['eye_device_master_m'],
      ray_unit_master=r['ray_unit_master'],gaze_gt_master_m=s,gaze_gt_source='device_ray_measured_depth_surface',
      surface_distance_m=r['recovered_distance_m'],first_hit_support_cameras=r['first_hit_support_cameras'],
      valid_perturbation_hits=n,jump_count=j,stability_evidence=r['stability_evidence'],
      stability_rule='3*jumps<=valid_hits; zero-hit evidence flagged unavailable',
      source_category=r['category'],recorded_surface_gap_m=r.get('recorded_surface_gap_m'),
      recorded_point_master_m=r.get('recorded_point_master_m'),old_gaze_origin_master_m=r.get('old_gaze_origin_master_m'),
      ego_timestamp_100ns=r['ego_timestamp_100ns'],gaze_timestamp_100ns=r['gaze_timestamp_100ns'],
      exo_rgb_members=r['exo_rgb_members'],exo_depth_members=r['exo_depth_members'],
      source_official_split=r['split'],training_split=None,protocol_version=policy['version'],
      noise='none',noise_sigma_fraction=0,manual_review=review.get(cid))
     line=json.dumps(out,ensure_ascii=False,separators=(',',':'))+'\n'
     files['surface_gt_auto_all'].write(line)
     if final:
      files['surface_gt_all'].write(line)
      if in_noh52:files['surface_gt_noh52'].write(line)
    if cid in review:case_checks.append(dict(audit,review=review[cid]))
 finally:
  for f in files.values():f.close()
 assert len(seen)==219731 and len(recordings)==125
 assert source_hash.hexdigest()==expected['outputs']['all_frames.jsonl']
 assert stats['all']['has_surface']==134109 and stats['noh52']['has_surface']==124758
 assert len(case_checks)==12
 for scope,c in stats.items():
  assert c['official_frames']==c['has_surface']+c['no_surface']
  assert c['has_surface']==c['auto_pass']+c['rejected_gt_one_third']
  assert c['auto_pass']==c['final_pass']+c['manual_veto']
  assert c['final_pass']==sum(c['final_n'+str(n)] for n in range(9))
 summary=dict(status='complete',created_utc=datetime.now(timezone.utc).isoformat(),policy=policy,
  scopes={k:dict(v) for k,v in stats.items()},per_room={k:dict(v) for k,v in sorted(rooms.items())},
  per_scene={k:dict(v) for k,v in sorted(scenes.items())},valid_hits_by_jump_count=[dict(valid_hits=n,jump_count=j,count=c) for (n,j),c in sorted(hit_cross.items())],
  reviewed_12_cases=case_checks,source_verified_frames=len(seen),source_verified_recordings=len(recordings))
 dump(O/'summary.json',summary)
 lines=['# EgoBody 射线表面交点 GT：超过 1/3 跳变剔除','',
 '从全部 125 段、219,731 个官方帧重新筛选已有的新设备眼点射线求交结果。GT 改为中心表面交点；不要求记录点存在，不按记录点与表面点差值筛选。','',
 '公式：跳变 = 偏转交点距中心交点 >0.1 m；当 3×跳变数 > 有效偏转交点数 时剔除。缺失交点不进分母。原有 0 个有效偏转交点不触发剔除的处理保持不变，但标为证据缺失；1–4 个标为有限证据。','',
 '| 统计范围 | 官方帧数 | 有表面交点 | >1/3 跳变剔除 | 自动规则通过 | 已确认错标扣除 | 最终GT |',
 '|---|---:|---:|---:|---:|---:|---:|']
 for name,key in [('全部场景','all'),('排除 seminar_h52','noh52')]:
  c=stats[key];lines.append('| '+name+' | '+' | '.join(f'{c[k]:,}' for k in ['official_frames','has_surface','rejected_gt_one_third','auto_pass','manual_veto','final_pass'])+' |')
 lines+=['','## 最终 GT 的稳定性证据与来源','',
 '| 统计范围 | ≥5 有效交点 | 1–4 有效交点 | 0 有效交点 | 两点原本均存在 | 原本仅表面点 |',
 '|---|---:|---:|---:|---:|---:|']
 for name,key in [('全部场景','all'),('排除 seminar_h52','noh52')]:
  c=stats[key];lines.append('| '+name+' | '+' | '.join(f'{c[k]:,}' for k in ['final_evidence_available','final_evidence_limited','final_evidence_unavailable','final_both','final_surface_only'])+' |')
 lines+=['','## 按房间统计（已扣除明确错标；h52仅对照）','','| 房间 | 有表面交点 | 自动规则通过 | 最终GT | ≥5有效偏转交点 |','|---|---:|---:|---:|---:|']
 for rm,c in sorted(rooms.items()):lines.append('| '+rm+' | '+' | '.join(f'{c[k]:,}' for k in ['has_surface','auto_pass','final_pass','final_at_least5_hits'])+' |')
 lines+=['','## 已人工查看的12例','','| 例子 | 有效交点 | 跳变 | 新自动规则 | 人工结论 | 最终入选 |','|---|---:|---:|---|---|---|']
 for a in sorted(case_checks,key=lambda a:a['review']['gallery_id']):
  lines.append('| '+a['review']['gallery_id']+' | '+str(a['valid_hits'])+' | '+str(a['jump_count'])+' | '+('通过' if a['threshold_rule_pass'] else '剔除')+' | '+('手部误交' if a['manual_veto'] else '表面点正确')+' | '+('是' if a['final_noh52'] else '否')+' |')
 lines+=['','已确认错误的 recording_20211004_S19_S06_01:2323 为 0/8 跳变，会通过自动规则，因此显式人工排除；不回退到记录点。没有新增近距离阈值。',
 '','新阈值也会剔除你判断正确的 10_20_1（4/8）、20_50_1（3/8）、50_100_2（3/8）。这体现规则更严格造成的损失，不据此放宽本轮规则。',
 '','主清单：surface_gt_noh52.jsonl。完整场景清单：surface_gt_all.jsonl。纯自动规则对照：surface_gt_auto_all.jsonl。逐帧决策：audit.jsonl。新划分尚未建立，未启动训练，候选点噪声仍为 none。',
 '','设备位置是眼点代理；保留原始方向、同步深度几何、旧GT和旧实验。']
 (O/'report.md').write_text('\n'.join(lines)+'\n')
 dump(O/'completed.json',dict(status='complete',completed_utc=datetime.now(timezone.utc).isoformat(),
  frames=len(seen),recordings=len(recordings),source_all_frames_sha256=source_hash.hexdigest(),
  source_script_sha256=digest(Path(__file__)),outputs={p.name:digest(p) for p in O.iterdir() if p.suffix in ['.jsonl','.json','.md'] and p.name!='completed.json'}))
 print(json.dumps(dict(scopes=summary['scopes'],per_room=summary['per_room'],reviewed_12=case_checks),ensure_ascii=False),flush=True)
if __name__=='__main__':main()
