"""Independent release audit of saved EgoBody labels (standard library only)."""
import csv,hashlib,json,math
from collections import Counter,defaultdict
from pathlib import Path

ROOT=Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project')
OUT=ROOT/'outputs/egobody_full_gt_20261021'
meta={r['recording_name']:r for r in csv.DictReader((ROOT/'data/egobody_full/archives/data_info_release.csv').open())}
splitmap={}
for row in csv.DictReader((ROOT/'data/egobody_full/archives/data_splits.csv').open()):
    for split,rec in row.items():
        if rec:splitmap[rec]=split
seen=defaultdict(set);kept_ids=set();counts=Counter();categories=Counter();sources=Counter();max_ray_error=0.
kept_hashes={};observed_ids=set();stability=Counter()
for line in (OUT/'all_frames_audit.jsonl').open():
    r=json.loads(line);rec=r['recording'];fid=r['frame'];info=meta[rec]
    assert int(info['start_frame'])<=fid<=int(info['end_frame'])
    assert fid not in seen[rec];seen[rec].add(fid)
    assert r['split']==splitmap[rec] and r['scene']==info['scene_name']
    counts['all']+=1
    if 'category' not in r:
        assert not r['keep'] and r['gaze_gt_master_m'] is None
        counts['input_rejected']+=1;continue
    record=r['recorded_point_master_m'];surface=r['recovered_point_master_m']
    category='both' if record is not None and surface is not None else 'recorded_only' if record is not None else 'surface_only' if surface is not None else 'neither'
    assert r['category']==category
    ref=surface if surface is not None else record
    gap=math.dist(record,surface) if record is not None and surface is not None else None
    if gap is not None:assert abs(gap-r['recorded_surface_gap_m'])<1e-12
    shifts=[math.dist(x['point_master_m'],ref) for x in r['perturbation'] if x['point_master_m'] is not None and ref is not None]
    jumps=sum(d>.1 for d in shifts)
    assert len(shifts)==r['valid_perturbation_hits'] and jumps==r['jump_count']
    evidence='unavailable' if not shifts else 'limited' if len(shifts)<5 else 'available'
    assert r['stability_evidence']==evidence
    expected=ref is not None and (gap is None or gap<.1) and not(jumps*2>len(shifts))
    assert r['keep']==expected
    if not expected:
        assert r['gaze_gt_master_m'] is None and r['gaze_gt_source'] is None
        counts['quality_rejected']+=1;continue
    point=r['gaze_gt_master_m'];expected_point=record if record is not None else surface
    assert point==expected_point
    source='recorded_distance' if record is not None else 'sensor_surface_intersection'
    assert r['gaze_gt_source']==source
    assert all(math.isfinite(x) for x in point)
    origin=r['eye_master_m'];direction=r['ray_unit_master']
    assert abs(math.dist(direction,[0,0,0])-1)<1e-10
    relative=[p-e for p,e in zip(point,origin)];t=sum(x*y for x,y in zip(relative,direction))
    assert t>0
    err=math.dist(relative,[t*x for x in direction]);max_ray_error=max(max_ray_error,err);assert err<1e-8
    kept_ids.add(r['case_id']);counts['retained']+=1;categories[category]+=1;sources[source]+=1
    kept_hashes[r['case_id']]=hashlib.sha256(line.encode()).digest();stability[evidence]+=1
    if evidence=='available':observed_ids.add(r['case_id'])
for rec,info in meta.items():assert seen[rec]==set(range(int(info['start_frame']),int(info['end_frame'])+1))
exported=set();export_counts={};hashes={}
for split in ['train','val','test']:
    p=OUT/f'gaze_gt_{split}.jsonl';n=0
    for line in p.open():
        r=json.loads(line);sid=r['case_id'];assert sid in kept_ids and sid not in exported and r['split']==split
        assert hashlib.sha256(line.encode()).digest()==kept_hashes[sid]
        exported.add(sid);n+=1
    export_counts[split]=n;hashes[p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
assert exported==kept_ids
main_ids=set()
for line in (OUT/'gaze_gt_all.jsonl').open():
    r=json.loads(line);assert r['case_id'] not in main_ids;main_ids.add(r['case_id'])
    assert hashlib.sha256(line.encode()).digest()==kept_hashes[r['case_id']]
assert main_ids==kept_ids
subset_ids=set()
for line in (OUT/'gaze_gt_stability_observed.jsonl').open():
    r=json.loads(line);sid=r['case_id'];assert sid not in subset_ids and sid in observed_ids
    assert hashlib.sha256(line.encode()).digest()==kept_hashes[sid];subset_ids.add(sid)
assert subset_ids==observed_ids
summary=json.loads((OUT/'summary.json').read_text());assert summary['retained']==counts['retained']
assert summary['retained_categories']==dict(categories) and summary['gt_sources']==dict(sources)
assert summary['stability_evidence_retained']==dict(stability) and summary['stability_observed_subset']==len(subset_ids)
assert summary['official_frames']==counts['all'] and summary['recordings']==len(seen)
for split,n in export_counts.items():assert summary['official_splits'][split]['retained']==n
result={'status':'passed','counts':dict(counts),'categories':dict(categories),'sources':dict(sources),
        'stability_evidence_retained':dict(stability),'stability_observed_subset':len(subset_ids),
        'official_split_exports':export_counts,'max_target_off_ray_m':max_ray_error,
        'exports_sha256':hashes,'audit_scope':'All official frames; independent point-gap and perturbation re-evaluation; record-first target choice; finite targets/on-ray; official split integrity; duplicate-free and content-identical exports; stability evidence flags and subset.'}
(OUT/'independent_validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(result,ensure_ascii=False,indent=2))
