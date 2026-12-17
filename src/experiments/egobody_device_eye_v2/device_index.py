"""Build device-head eye proxies; preserve recorded targets and every parent split."""
from __future__ import annotations
import collections,csv,hashlib,io,shutil
import numpy as np
from .base import *

def verify_index():
    if (OUT/'superseded.json').exists():
        raise RuntimeError('Old targets and splits superseded: rebuild from outputs/egobody_device_gt_20261027 before preparing or training')
    p=read(OUT/'indexed.json')
    for name,h in p['files'].items():
        assert digest(OUT/name)==h,'device index changed: '+name
    for name,h in p['parent_files'].items():
        assert digest(PARENT/name)==h,'parent manifest changed: '+name
    assert p['eye_source']==EYE_SOURCE and Path(p['storage'])==STORE
    assert STORE.is_relative_to(ROOT)
    return p

def build_index():
    from .prepare import gt_source
    if (OUT/'indexed.json').exists():return verify_index()
    OUT.mkdir(parents=True,exist_ok=True)
    source=rows(PARENT/'inputs.jsonl');labels=rows(PARENT/'labels.jsonl')
    wanted={r['sample_id'] for r in source};timestamps={}
    with (GT/'gaze_gt_all.jsonl').open() as stream:
        for line in stream:
            r=json.loads(line)
            if r['case_id'] in wanted:
                timestamps[r['case_id']]=(int(r['ego_timestamp_100ns']),int(r['gaze_timestamp_100ns']))
    assert len(timestamps)==len(source)
    assert len(source)==len(labels)==51213
    assert [r['sample_id'] for r in source]==[r['sample_id'] for r in labels]
    assert all(r['source']=='recorded_distance' and r['source_category']=='both' and r['recorded_surface_gap_m']<.1 for r in labels)
    oldsplit=read(PARENT/'splits.json')
    assert 'seminar_h52' not in oldsplit['assignment'] and all(r['room']!='seminar_h52' for r in source)
    grouped=collections.defaultdict(list)
    for i,row in enumerate(source):grouped[row['recording']].append((i,row))
    reader=gt_source().ArchiveReader();new=[None]*len(source);audit=[];members=[]
    try:
        for rec,group in grouped.items():
            idx=gt_source().load_index(rec)
            T=np.asarray(idx['calibration']['cal_trans/holo_to_kinect12.json']['trans'],float)
            assert T.shape==(4,4) and np.isfinite(T).all() and np.allclose(T[3],[0,0,0,1])
            data=reader.read('egocentric_gaze.zip',idx['gaze'][0])
            times=[];poses=[];origins=[]
            for raw in csv.reader(io.StringIO(data.decode('utf-8-sig'))):
                times.append(int(raw[0]));poses.append(np.asarray(raw[1:17],float).reshape(4,4));origins.append(raw[852:855])
            times=np.asarray(times,np.int64);poses=np.asarray(poses);origins=np.asarray(origins,float)
            assert len(times)
            out_of_order=int((np.diff(times)<0).sum())
            order=np.argsort(times,kind='stable');sorted_times=times[order]
            members.append(dict(recording=rec,archive='egocentric_gaze.zip',member=idx['gaze'][0][-1],
                member_sha256=hashlib.sha256(data).hexdigest(),out_of_order_timestamp_steps=out_of_order,
                recording_index_sha256=digest(GT/'index'/f'{rec}.json.gz')))
            for i,row in group:
                entry=idx['ego'][str(row['frame'])]
                ts=int(Path(entry[-1]).name.split('_')[0])
                # Match frozen GT's stable-sort + searchsorted algorithm, including duplicate
                # timestamp and equal-distance tie handling; argmin in raw row order differs.
                k=int(np.searchsorted(sorted_times,ts))
                choices=[j for j in [k-1,k] if 0<=j<len(sorted_times)]
                k=min(choices,key=lambda j:abs(int(sorted_times[j])-ts));gi=int(order[k])
                assert (ts,int(times[gi]))==timestamps[row['sample_id']],'frozen GT timestamp mismatch'
                delta=abs(int(times[gi])-ts)/10000.
                assert delta<=20.,(row['sample_id'],'head/RGB timestamp mismatch',delta)
                pose=poses[gi]
                assert np.isfinite(pose).all() and np.allclose(pose[3],[0,0,0,1],atol=1e-5)
                assert np.allclose(pose[:3,:3].T@pose[:3,:3],np.eye(3),atol=1e-3)
                head=T[:3,:3]@pose[:3,3]+T[:3,3]
                oldeye=T[:3,:3]@origins[gi]+T[:3,3]
                assert np.allclose(oldeye,row['eye_annotation_master_m'],rtol=0,atol=1e-6),'source-row mismatch '+row['sample_id']
                nr={k:v for k,v in row.items() if k!='eye_annotation_master_m'}
                nr.update(eye_source=EYE_SOURCE,eye_device_master_m=head.tolist());new[i]=nr
                audit.append(dict(sample_id=row['sample_id'],scene=row['scene'],recording=rec,
                    device_head_master_m=head.tolist(),old_eye_master_m=oldeye.tolist(),
                    old_eye_to_device_cm=float(np.linalg.norm(head-oldeye)*100),
                    rgb_timestamp_100ns=str(ts),device_timestamp_100ns=str(times[gi]),device_row_index=gi,
                    head_rgb_delta_ms=delta,device_member=idx['gaze'][0][-1]))
            print('DEVICE_INDEX',rec,len(group),'done',len(audit),'/',len(source),flush=True)
            save(OUT/'index_progress.json',dict(status='running',done=len(audit),total=len(source),recording=rec,updated_utc=now()))
    finally:reader.close()
    assert all(r is not None for r in new)
    jsonl(OUT/'inputs.jsonl',new);shutil.copy2(PARENT/'labels.jsonl',OUT/'labels.jsonl')
    camera_source=ROOT/'outputs/egobody_gaze400_v1/cameras.json'
    shutil.copy2(camera_source,OUT/'cameras.json')
    save(OUT/'splits.json',dict(oldsplit,input_sha256=digest(OUT/'inputs.jsonl')))
    jsonl(OUT/'device_eye_audit.jsonl',audit);save(OUT/'source_members.json',members)
    scene=collections.Counter(r['scene'] for r in new);errors=np.array([r['old_eye_to_device_cm'] for r in audit])
    split_audit=dict(status='passed',counts=oldsplit['counts'],samples=len(new),all_retained_assignments_unchanged=True,
        excluded_rooms=['seminar_h52'],assignment_sha256=digest(OUT/'splits.json'),
        parent_assignment_sha256=digest(PARENT/'splits.json'),groups=list(oldsplit['assignment']))
    save(OUT/'split_audit.json',split_audit)
    names=['inputs.jsonl','labels.jsonl','cameras.json','splits.json','split_audit.json','device_eye_audit.jsonl','source_members.json']
    result=dict(status='complete',version='egobody-device-eye-index-v2',eye_source=EYE_SOURCE,
        samples=len(new),recordings=len(grouped),scenes=len(scene),rooms=len({r['room'] for r in new}),per_scene=dict(scene),
        max_head_rgb_delta_ms=max(r['head_rgb_delta_ms'] for r in audit),
        old_eye_to_device_cm=dict(min=float(errors.min()),median=float(np.median(errors)),p95=float(np.quantile(errors,.95)),max=float(errors.max()),over10cm=int((errors>10).sum())),
        storage=str(STORE),files={name:digest(OUT/name) for name in names},
        parent_files={name:digest(PARENT/name) for name in ['inputs.jsonl','labels.jsonl','splits.json','protocol.json']},
        camera_source=str(camera_source),camera_source_sha256=digest(camera_source),
        labels_unchanged=digest(OUT/'labels.jsonl')==digest(PARENT/'labels.jsonl'),
        all_retained_assignments_unchanged=read(OUT/'splits.json')['assignment']==oldsplit['assignment'],
        head_crop='0.30m x 0.30m camera-facing crop; SAME device-head proxy at (0.5,0.4); clipped to image',
        input_policy='Exocentric RGB and calibration plus synchronized device head position; no eye-gaze origin, gaze direction, distance, target, ego RGB, or measured depth in model input',
        regeneration_required=['head crops','GaT views','head SigLIP grids','triangulated eye proxy','scene scale','radial interval','train-only W1 r0','angular WSE400','N025 coordinates','projection masks','angular labels and metrics'],
        source_gt_sha256=digest(GT/'gaze_gt_all.jsonl'),all_source_timestamps_match_frozen_gt=True,training_started=False,created_utc=now())
    assert result['labels_unchanged'] and result['all_retained_assignments_unchanged']
    save(OUT/'indexed.json',result);save(OUT/'index_progress.json',dict(status='complete',done=len(new),total=len(new),updated_utc=now()))
    print('INDEXED',json.dumps(result,ensure_ascii=False),flush=True)
    return result
