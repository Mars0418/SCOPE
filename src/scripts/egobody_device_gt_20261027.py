"""Full original-range device-eye GT recomputation; preserve unfiltered pair gaps."""
from __future__ import annotations
import argparse,ast,collections,csv,datetime,hashlib,importlib.util,io,json,math,os,shutil,time,traceback
from pathlib import Path
import numpy as np
import cv2
R=Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project')
OLD=R/'outputs/egobody_full_gt_20261021'
OUT=R/'outputs/egobody_device_gt_20261027'
SCRIPT=Path(__file__).resolve()
spec=importlib.util.spec_from_file_location('egobody_original_gt_reader',R/'src/scripts/egobody_full_gt_20261021.py')
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
now=old.now;clean=old.clean;save=old.save;unit=old.unit;trans=old.trans
def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()
POLICY=dict(old.POLICY,version='egobody-device-gt-20261027-v3',
    eye='same-row HoloLens head-pose translation, transformed by holo_to_kinect12',
    direction='unchanged official gaze direction, rotated from HoloLens world to master Kinect; no extra head rotation',
    recorded_point='new_device_eye + unit_official_direction * original_positive_recorded_distance',
    surface_point='fresh nearest intersection from NEW device eye and same official direction with same-time measured Kinect triangles',
    distribution='all raw-range valid pairs before agreement and stability filtering; preserve missing-point categories separately',
    splits='official split retained as source metadata only; no new training split created',
    candidate_coordinate_noise='none; N025 disabled',
    prior_threshold='gap<0.1m and angular stability retained only as diagnostic eligibility; not a prefilter for distribution',
    scope='all 125 original recordings, 219731 official frame IDs; report both full set and no-h52 subset')

def filter_points(recorded,surface,perturbed):
    return old.filter_points(recorded,surface,perturbed)

class Recording(old.Recording):
    def __init__(self,rec):
        super().__init__(rec)
        raw=self.reader.read('egocentric_gaze.zip',self.idx['gaze'][0])
        times=[];heads=[]
        for row in csv.reader(io.StringIO(raw.decode('utf-8-sig'))):
            times.append(int(row[0]));heads.append(np.asarray(row[1:17],float).reshape(4,4))
        self.source_order=np.argsort(np.asarray(times,np.int64),kind='stable')
        assert np.array_equal(np.asarray(times,np.int64)[self.source_order],self.times)
        self.head=np.asarray(heads)[self.source_order]
    def process(self,fid):
        info=self.idx['info'];key=str(fid)
        base={'case_id':f'EgoBody:{self.rec}:{fid}','recording':self.rec,'scene':info['scene_name'],
              'frame':fid,'split':self.idx['split'],'wearer_identity':info['body_idx_fpv'],
              'coordinate_frame':'master_Kinect_RGB','unit':'m','keep':False,'gaze_gt_master_m':None,
              'gaze_gt_source':None,'protocol_version':POLICY['version']}
        def reject(reason):return dict(base,rejection_reasons=[reason],primary_rejection_reason=reason)
        e=self.idx['ego'].get(key)
        if e is None:return reject('missing_ego_RGB_in_official_frame_range')
        ts=int(Path(e[-1]).name.split('_')[0]);k=int(np.searchsorted(self.times,ts))
        choices=[j for j in [k-1,k] if 0<=j<len(self.times)];k=min(choices,key=lambda j:abs(int(self.times[j])-ts))
        dt=abs(int(self.times[k])-ts)/10000
        base.update(ego_timestamp_100ns=str(ts),gaze_timestamp_100ns=str(int(self.times[k])),gaze_rgb_delta_ms=dt,
                    ego_image_member=e[-1])
        if ts<int(self.times[0]) or ts>int(self.times[-1]) or dt>20:return reject('gaze_time_mismatch')
        row=self.gaze[k]
        if row[0]!=1 or not np.isfinite(row[5:8]).all() or np.linalg.norm(row[5:8])<=1e-8:
            return reject('invalid_gaze_ray')
        if not np.isfinite(row[8]) or abs(row[8])>1e-4:return reject('invalid_gaze_homogeneous_coordinates')
        if str(ts) not in self.pv:return reject('missing_exact_PV_pose')
        pv=self.pv[str(ts)]
        if not np.isfinite(np.asarray(pv[1:19],float)).all():return reject('invalid_PV_pose')
        rgb=self.idx['rgb'].get(key,{});depth=self.idx['depth'].get(key,{})
        shared=sorted(set(rgb)&set(depth));cams=[cam for cam in shared if cam in self.cameras]
        if not cams:return reject('no_synchronized_calibrated_RGBD')
        base.update(exo_rgb_members={c:rgb[c][-1] for c in cams},exo_depth_members={c:depth[c][-1] for c in cams},
                    unpaired_rgb_cameras=sorted(set(rgb)-set(depth)),unpaired_depth_cameras=sorted(set(depth)-set(rgb)),
                    uncalibrated_paired_cameras=sorted(set(shared)-set(cams)))
        head=self.head[k]
        if not np.isfinite(head).all() or not np.allclose(head[3],[0,0,0,1],atol=1e-5) or not np.allclose(head[:3,:3].T@head[:3,:3],np.eye(3),atol=1e-3):
            return reject('invalid_device_head_pose')
        origin=trans(head[:3,3][None],self.T)[0];direction=unit(self.T[:3,:3]@unit(row[5:8]))
        oldeye=trans(row[1:4][None],self.T)[0] if np.isfinite(row[1:4]).all() else None
        base.update(eye_source='hololens_head_pose_translation',device_csv_row_index=int(self.source_order[k]),
                    eye_device_master_m=origin,old_gaze_origin_master_m=oldeye,
                    old_eye_to_device_m=float(np.linalg.norm(origin-oldeye)) if oldeye is not None else None)
        rd=float(row[9]) if np.isfinite(row[9]) and row[9]>0 else None
        recorded=origin+direction*rd if rd is not None else None
        a=np.cross(direction,[0.,1.,0.])
        if np.linalg.norm(a)<1e-8:a=np.cross(direction,[1.,0.,0.])
        a=unit(a);b=unit(np.cross(direction,a));directions=[direction];perturb_meta=[]
        for axis,vec in [('a',a),('b',b)]:
            for deg in [-2,-1,1,2]:
                angle=math.radians(deg);directions.append(unit(direction*math.cos(angle)+vec*math.sin(angle)))
                perturb_meta.append({'axis':axis,'angle_deg':deg})
        distances,support,stats=self.cast(origin,np.stack(directions),{c:depth[c] for c in cams})
        surface=origin+direction*distances[0] if np.isfinite(distances[0]) else None
        filtered=filter_points(recorded,surface,[origin+d*t if np.isfinite(t) else None for d,t in zip(directions[1:],distances[1:])])
        base.update(filtered,eye_master_m=origin,ray_unit_master=direction,recorded_distance_m=rd,
                    recorded_point_master_m=recorded,recovered_distance_m=distances[0],recovered_point_master_m=surface,
                    first_hit_support_cameras=support,depth_camera_stats=stats,
                    perturbation=[dict(m,distance_m=t,point_master_m=(origin+d*t if np.isfinite(t) else None),
                                      distance_to_reference_m=delta,jump=jump) for m,t,d,delta,jump in zip(perturb_meta,distances[1:],directions[1:],filtered.pop('_deltas'),filtered.pop('_jumps'))])
        base.pop('_deltas',None);base.pop('_jumps',None)
        if base['keep'] and self.scene_T is not None:base['gaze_gt_scene_m']=trans(np.asarray(base['gaze_gt_master_m'])[None],self.scene_T)[0]
        base['both_gap_lt10cm']=base['category']=='both' and base['recorded_surface_gap_m']<.1
        base['unfiltered_recorded_target_master_m']=recorded
        base['training_split']=None
        if recorded is not None and surface is not None:
            assert abs(base['recorded_surface_gap_m']-abs(rd-float(distances[0])))<1e-7
        return clean(base)

def verify_protocol():
    p=json.loads((OUT/'protocol.json').read_text())
    assert p['policy']==POLICY
    for rel,h in p['sources'].items():assert digest(R/rel)==h,'source changed '+rel
    for name,st in p['archive_stats'].items():
        s=(old.ARCH/name).stat();assert s.st_size==st['bytes'] and s.st_mtime_ns==st['mtime_ns']
    return p

def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    source=json.loads((OLD/'protocol.json').read_text())
    names=json.loads((OLD/'recordings.json').read_text())
    files=[SCRIPT,old.SCRIPT,old.SCRIPT.with_suffix('.cpp'),OLD/'libegobody_rays.so',OLD/'camera_parameters.json',OLD/'recordings.json']
    files+=sorted((OLD/'index').glob('*.json.gz'))
    p=dict(policy=POLICY,sources={str(f.relative_to(R)):digest(f) for f in files},
        archive_stats=source['archive_stats'],recordings=names,official_frames=source['official_frame_count'],created_utc=now())
    assert p['official_frames']==219731 and len(names)==125
    dest=OUT/'protocol.json'
    if dest.exists():assert json.loads(dest.read_text())==p
    else:
        save(dest,p);shutil.copy2(SCRIPT,OUT/'source_snapshot.py')
    jobs=[]
    for i,rec in enumerate(names):
        idx=old.load_index(rec)
        jobs.append(dict(index=i,recording=rec,scene=idx['info']['scene_name'],first=int(idx['info']['start_frame']),last=int(idx['info']['end_frame'])))
    save(OUT/'recordings.json',jobs)
    print('PREPARED',len(jobs),sum(r['last']-r['first']+1 for r in jobs),flush=True)

def allocation():
    return dict(job_id=os.environ.get('SLURM_JOB_ID'),node=os.environ.get('SLURMD_NODENAME'),
        gpu_indices=os.environ.get('SLURM_JOB_GPUS'),started_utc=now())

def worker(index):
    verify_protocol();jobs=json.loads((OUT/'recordings.json').read_text());job=jobs[index];rec=job['recording']
    dest=OUT/'recordings'/rec;dest.mkdir(parents=True,exist_ok=True);ph=digest(OUT/'protocol.json')
    if (dest/'complete.json').exists():
        done=json.loads((dest/'complete.json').read_text());assert done['protocol_sha256']==ph and digest(dest/'audit.jsonl')==done['audit_sha256']
        print('ALREADY_COMPLETE',rec);return
    ctx=Recording(rec);start=time.monotonic();path=dest/'audit.jsonl';seen=set();counts=collections.Counter()
    if path.exists():
        with path.open('rb+') as f:
            while True:
                pos=f.tell();line=f.readline()
                if not line:break
                if not line.endswith(b'\n'):f.truncate(pos);break
                row=json.loads(line);assert row['frame'] not in seen;seen.add(row['frame'])
                counts[row.get('category',row['primary_rejection_reason'])]+=1
    save(dest/'allocation.json',allocation())
    try:
        with path.open('a') as f:
            for fid in range(job['first'],job['last']+1):
                if fid in seen:continue
                row=ctx.process(fid);assert row['protocol_version']==POLICY['version']
                f.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
                seen.add(fid);counts[row.get('category',row['primary_rejection_reason'])]+=1
                if len(seen)%100==0:
                    f.flush();save(dest/'status.json',dict(status='running',done=len(seen),expected=job['last']-job['first']+1,counts=dict(counts),seconds=time.monotonic()-start,updated_utc=now()))
                    print('PROGRESS',rec,len(seen),job['last']-job['first']+1,round(time.monotonic()-start,1),flush=True)
    except Exception:
        save(dest/'failure.json',dict(status='failed',traceback=traceback.format_exc(),updated_utc=now()));raise
    finally:ctx.close()
    assert seen==set(range(job['first'],job['last']+1))
    save(dest/'complete.json',dict(status='complete',frames=len(seen),counts=dict(counts),seconds=time.monotonic()-start,audit_sha256=digest(path),protocol_sha256=ph,completed_utc=now()))
    print('COMPLETE',rec,len(seen),round(time.monotonic()-start,1),flush=True)

def pilot():
    verify_protocol();cases=json.loads((OLD/'regression.json').read_text())['cases']
    cases=[r['case_id'] for r in cases]
    diagnosis=R/'outputs/egobody_gaze400_noh52_v1/curves/cases_20261026_232155_EDT/diagnosis_20261027/eye_head_diagnosis.json'
    independent={r['sample_id']:r for r in json.loads(diagnosis.read_text())['cases']}
    cases=list(dict.fromkeys(cases+list(independent)));reports=[];cache={}
    for sid in cases:
        _,rec,fid=sid.split(':')
        if rec not in cache:cache[rec]=Recording(rec)
        row=cache[rec].process(int(fid));assert row.get('eye_source')=='hololens_head_pose_translation'
        e=np.asarray(row['eye_master_m']);d=np.asarray(row['ray_unit_master'])
        if sid in independent:assert np.linalg.norm(e-independent[sid]['headset_head_master_m'])<1e-6
        if row['recorded_point_master_m'] is not None:
            assert np.linalg.norm(np.asarray(row['recorded_point_master_m'])-(e+d*row['recorded_distance_m']))<1e-7
        if row['recovered_point_master_m'] is not None:
            assert np.linalg.norm(np.asarray(row['recovered_point_master_m'])-(e+d*row['recovered_distance_m']))<1e-7
        reports.append(row)
    for c in cache.values():c.close()
    # Synthetic plane tests exercise the actual native triangle ray caster.
    fn=old.native();world=np.array([[[-.02,-.02,2.],[.02,-.02,2.]],[[-.02,.02,2.],[.02,.02,2.]]],np.float32)
    valid=np.ones((2,2),np.uint8);direction=np.array([[0.,0.,1.]],np.float64)
    for origin,expected in [(np.array([0.,0.,0.]),2.),(np.array([.005,0.,.5]),1.5)]:
        hit=np.empty(1,np.float64);fn(world,valid,2,2,origin,direction,1,.1,.1,8.,hit);assert abs(hit[0]-expected)<1e-7
    save(OUT/'pilot.json',dict(status='passed',cases=reports,case_count=len(reports),independent_head_checks=len(independent),
        synthetic_new_origin_intersection_checks=2,allocation=allocation(),completed_utc=now()))
    print('PILOT_PASSED',len(reports),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','pilot','worker']);p.add_argument('--index',type=int)
    a=p.parse_args();cv2.setNumThreads(1)
    if a.stage=='prepare':prepare()
    elif a.stage=='pilot':pilot()
    else:worker(a.index)
if __name__=='__main__':main()
