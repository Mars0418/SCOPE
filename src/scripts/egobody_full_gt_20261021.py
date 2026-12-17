"""Full EgoBody gaze labels under the 2026-10-21 user-approved pilot policy.

Read immutable official ZIPs by indexed member offsets; write resumable per-recording
audit records. Official splits are preserved. Labels are in master Kinect RGB meters.
"""
from __future__ import annotations
import os
for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(_name,'1')
import argparse, ast, csv, ctypes, gzip, hashlib, io, json, math, re, struct
import sys, time, zipfile, zlib
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import cv2
import numpy as np

ROOT=Path(os.environ.get('EGOBODY_PROJECT','/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project'))
ARCH=ROOT/'data/egobody_full/archives'
OUT=ROOT/'outputs/egobody_full_gt_20261021'
SCRIPT=Path(__file__).resolve()
POLICY={
    'version':'egobody_full_gt_20261021_v1',
    'scope':'all 125 official recordings and every frame in official inclusive bounds; no temporal subsampling',
    'unit':'m','coordinate_frame':'master_Kinect_RGB_per_recording',
    'splits':'official data_splits.csv unchanged; no resplit',
    'pairing':'official same frame ID across cameras; nearest gaze within coverage and <=20 ms; exact ego PV timestamp',
    'required_inputs':'ego RGB/PV + valid gaze ray + at least one same-frame Kinect RGB-D pair with calibration',
    'surface':'synchronized measured Kinect depth only; no static mesh, predicted reconstruction or hole filling',
    'depth_scale_m':0.000125,'valid_depth_m':[0.1,8.0],
    'mesh_max_3d_edge_m':0.05,'ray_distance_m':[0.1,8.0],
    'surface_selection':'nearest actual continuous-triangle intersection across available cameras',
    'support_cluster_m':0.04,
    'agreement':'both points require Euclidean gap strictly <0.1 m; equality excluded per latest user wording',
    'final_target':'recorded point whenever available and rules pass; otherwise recovered surface point',
    'missing_distance_fallback':None,
    'perturbation_angles_deg':[-2,-1,1,2],'perturbation_axes':2,
    'stability_reference':'central surface point if available; otherwise recorded point',
    'jump_threshold_m':0.1,'majority_denominator':'valid perturbed surface hits; strictly more than half',
    'missing_perturbed_hits':'not a jump and not proof of stability; flag 0 hits unavailable, 1-4 hits limited',
    'limited_stability_policy':'retain when original rules pass; expose flags and a separate well-observed subset',
    'human_review':'pilot reviewed by user; full data filtered automatically, not individually human accepted',
    'raw_data':'preserved; ZIP members referenced, not bulk extracted',
}
def now():return datetime.now(timezone.utc).isoformat()
def clean(x):
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [clean(v) for v in x]
    if isinstance(x,np.ndarray):return clean(x.tolist())
    if isinstance(x,np.generic):return clean(x.item())
    if isinstance(x,float) and not math.isfinite(x):return None
    return x
def save(p,x):
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(clean(x),ensure_ascii=False,indent=2,allow_nan=False)+'\n');tmp.replace(p)
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def unit(v):
    n=np.linalg.norm(v)
    if not np.isfinite(n) or n<=1e-12:raise ValueError('invalid direction norm')
    return np.asarray(v,dtype=np.float64)/n
def trans(p,T):return np.asarray(p)@T[:3,:3].T+T[:3,3]
def entry(i):return [i.header_offset,i.compress_size,i.file_size,i.CRC,i.compress_type,i.filename]

class ArchiveReader:
    def __init__(self):self.handles={}
    def read(self,archive,e):
        if archive not in self.handles:self.handles[archive]=(ARCH/archive).open('rb')
        f=self.handles[archive];offset,compressed,size,crc,method,name=e
        f.seek(offset);header=f.read(30)
        if len(header)!=30 or header[:4]!=b'PK\x03\x04':raise ValueError('bad ZIP header '+name)
        flags=struct.unpack_from('<H',header,6)[0]
        if flags&1:raise ValueError('encrypted ZIP member '+name)
        fn,extra=struct.unpack_from('<HH',header,26);actual=f.read(fn).decode('utf-8')
        if actual!=name:raise ValueError('ZIP member offset mismatch '+name)
        f.seek(extra,1);raw=f.read(compressed)
        if len(raw)!=compressed:raise ValueError('truncated ZIP member '+name)
        data=zlib.decompress(raw,-15) if method==8 else raw if method==0 else None
        if data is None:raise ValueError('unsupported ZIP compression')
        if len(data)!=size or zlib.crc32(data)&0xffffffff!=crc:raise ValueError('ZIP CRC/size mismatch '+name)
        return data
    def close(self):
        for f in self.handles.values():f.close()
        self.handles={}

def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'protocol.json').exists():
        p=json.loads((OUT/'protocol.json').read_text())
        if p['policy']!=POLICY:raise RuntimeError('Existing protocol differs; use a new version')
        if (OUT/'prepare_complete.json').exists():print('PREPARE_ALREADY_COMPLETE');return
    rows=list(csv.DictReader((ARCH/'data_info_release.csv').open()))
    splits={}
    for row in csv.DictReader((ARCH/'data_splits.csv').open()):
        for s,rec in row.items():
            if rec:
                if rec in splits:raise ValueError('recording in multiple official splits')
                splits[rec]=s
    indices={r['recording_name']:{'info':r,'split':splits[r['recording_name']],
        'ego':{},'pv':[],'gaze':[],'rgb':{},'depth':{},'calibration':{}} for r in rows}
    params={}
    with zipfile.ZipFile(ARCH/'kinect_cam_params.zip') as z:
        for i in z.infolist():
            if not i.is_dir() and i.filename.endswith('.json'):params[i.filename]=json.loads(z.read(i))
    with zipfile.ZipFile(ARCH/'calibrations.zip') as z:
        for i in z.infolist():
            parts=i.filename.split('/')
            if not i.is_dir() and len(parts)>2 and parts[1] in indices and i.filename.endswith('.json'):
                indices[parts[1]]['calibration']['/'.join(parts[2:])]=json.loads(z.read(i))
    counts={};archive_stats={}
    for archive in ['egocentric_gaze.zip','egocentric_color.zip','kinect_depth.zip','kinect_color.zip']:
        start=time.monotonic();n=0
        with zipfile.ZipFile(ARCH/archive) as z:
            for i in z.infolist():
                if i.is_dir():continue
                parts=i.filename.split('/')
                if len(parts)<3 or parts[1] not in indices:continue
                idx=indices[parts[1]];name=parts[-1]
                if archive=='egocentric_gaze.zip' and name.endswith('_head_hand_eye.csv'):idx['gaze'].append(entry(i));n+=1
                elif archive=='egocentric_color.zip' and name.endswith('_pv.txt'):idx['pv'].append(entry(i));n+=1
                else:
                    m=re.search(r'frame_(\d+)\.(jpg|png)$',name)
                    if not m:continue
                    fid=int(m[1]);info=idx['info']
                    if not int(info['start_frame'])<=fid<=int(info['end_frame']):continue
                    if archive=='egocentric_color.zip':
                        if str(fid) in idx['ego']:raise ValueError('duplicate ego frame ID')
                        idx['ego'][str(fid)]=entry(i)
                    else:
                        field='depth' if archive=='kinect_depth.zip' else 'rgb';cam=parts[-2]
                        if cam in idx[field].setdefault(str(fid),{}):raise ValueError('duplicate camera frame')
                        idx[field][str(fid)][cam]=entry(i)
                    n+=1
        counts[archive]=n;st=(ARCH/archive).stat();archive_stats[archive]={'bytes':st.st_size,'mtime_ns':st.st_mtime_ns}
        print('INDEXED',archive,n,'seconds',round(time.monotonic()-start,2),flush=True)
    names=sorted(indices)
    for name in names:
        idx=indices[name]
        if len(idx['gaze'])!=1 or len(idx['pv'])!=1:raise ValueError('ambiguous gaze/PV file '+name)
        p=OUT/'index'/f'{name}.json.gz';p.parent.mkdir(exist_ok=True)
        with gzip.open(p,'wt',encoding='utf-8') as f:json.dump(idx,f,separators=(',',':'))
    save(OUT/'camera_parameters.json',params);save(OUT/'recordings.json',names)
    protocol={'created_utc':now(),'policy':POLICY,'recordings':len(rows),
        'official_frame_count':sum(int(r['end_frame'])-int(r['start_frame'])+1 for r in rows),
        'scenes':sorted(set(r['scene_name'] for r in rows)),'archive_stats':archive_stats,
        'metadata_sha256':{n:digest(ARCH/n) for n in ['data_info_release.csv','data_splits.csv']},
        'source_sha256':{SCRIPT.name:digest(SCRIPT),SCRIPT.with_suffix('.cpp').name:digest(SCRIPT.with_suffix('.cpp'))},
        'historical_filter_sha256':digest(ROOT/'src/scripts/egobody_target_filter_20261018.py'),
        'historical_geometry_sha256':digest(ROOT/'src/scripts/egobody_target_review_20261017.py')}
    save(OUT/'protocol.json',protocol);save(OUT/'prepare_complete.json',{'status':'complete','indexed':counts,'recordings':len(names)})
    print('PREPARE_COMPLETE',counts,flush=True)

def load_index(rec):
    with gzip.open(OUT/'index'/f'{rec}.json.gz','rt') as f:return json.load(f)

def native():
    lib=ctypes.CDLL(str(OUT/'libegobody_rays.so'));fn=lib.intersect_depth_mesh
    fn.argtypes=[np.ctypeslib.ndpointer(np.float32,flags='C_CONTIGUOUS'),np.ctypeslib.ndpointer(np.uint8,flags='C_CONTIGUOUS'),
        ctypes.c_int,ctypes.c_int,np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS'),
        np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS'),ctypes.c_int,ctypes.c_double,ctypes.c_double,ctypes.c_double,
        np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')]
    fn.restype=ctypes.c_int64
    return fn

class Recording:
    def __init__(self,rec):
        self.rec=rec;self.idx=load_index(rec);self.reader=ArchiveReader();self.fn=native();self.ray_cache={}
        self.params=json.loads((OUT/'camera_parameters.json').read_text());self.cal=self.idx['calibration']
        self.T=np.asarray(self.cal['cal_trans/holo_to_kinect12.json']['trans'],float)
        self.scene_T=None
        for name,value in self.cal.items():
            if name.startswith('cal_trans/kinect12_to_world/'):
                if self.scene_T is not None:raise ValueError('ambiguous world transform')
                self.scene_T=np.asarray(value['trans'],float)
        data=self.reader.read('egocentric_gaze.zip',self.idx['gaze'][0]).decode('utf-8-sig')
        times=[];values=[]
        for row in csv.reader(io.StringIO(data)):
            times.append(int(row[0]));values.append([float(x) for x in row[851:861]])
        order=np.argsort(np.asarray(times,dtype=np.int64),kind='stable')
        self.times=np.asarray(times,dtype=np.int64)[order];self.gaze=np.asarray(values,float)[order]
        if not len(self.times):raise ValueError('empty gaze file')
        data=self.reader.read('egocentric_color.zip',self.idx['pv'][0]).decode('utf-8-sig')
        lines=data.splitlines();self.pv_header=ast.literal_eval(lines[0]);self.pv={}
        for row in csv.reader(lines[1:]):
            if row:
                if row[0] in self.pv:raise ValueError('duplicate PV timestamp')
                self.pv[row[0]]=row
        self.cameras={}
        extrinsics={'sub_1':'kinect_11to12_color.json','sub_2':'kinect_13to12_color.json',
                    'sub_3':'kinect_14to12_color.json','sub_4':'kinect_15to12_color.json'}
        for cam in ['master','sub_1','sub_2','sub_3','sub_4']:
            path='cal_trans/'+extrinsics.get(cam,'')
            if cam!='master' and path not in self.cal:continue
            ir=self.params[f'kinect_cam_params/kinect_{cam}/IR.json'];rgb=self.params[f'kinect_cam_params/kinect_{cam}/Color.json']
            T=np.eye(4) if cam=='master' else np.asarray(self.cal[path]['trans'],float)
            self.cameras[cam]={'K':np.asarray(ir['camera_mtx'],float),'dist':np.asarray(ir['k'],float),
                'depth_to_master':T@np.asarray(ir['ext_depth2color'],float),'rgb_to_master':T,
                'rgb_K':rgb['camera_mtx'],'rgb_distortion':rgb['k']}
    def close(self):self.reader.close()
    def depth(self,e):
        raw=self.reader.read('kinect_depth.zip',e)
        image=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_UNCHANGED)
        if image is None or image.ndim!=2 or image.dtype!=np.uint16:raise ValueError('invalid Kinect depth '+e[-1])
        return image.astype(np.float32)*POLICY['depth_scale_m']
    def cast(self,origin,directions,entries):
        distances=[];stats=[]
        for cam,e in sorted(entries.items()):
            c=self.cameras[cam];depth=self.depth(e);h,w=depth.shape;key=(cam,h,w)
            if key not in self.ray_cache:
                yy,xx=np.mgrid[:h,:w];uv=np.stack([xx,yy],-1).astype(float)
                xy=cv2.undistortPoints(uv.reshape(-1,1,2),c['K'],c['dist']).reshape(h,w,2)
                self.ray_cache[key]=np.concatenate([xy,np.ones((h,w,1))],-1)
            xyz=self.ray_cache[key]*depth[...,None]
            world=np.ascontiguousarray(trans(xyz.reshape(-1,3),c['depth_to_master']).reshape(h,w,3),dtype=np.float32)
            valid=np.ascontiguousarray(np.isfinite(depth)&(depth>=.1)&(depth<=8),dtype=np.uint8)
            result=np.empty(len(directions),np.float64)
            faces=self.fn(world,valid,h,w,np.ascontiguousarray(origin,np.float64),np.ascontiguousarray(directions,np.float64),len(directions),.05,.1,8.,result)
            distances.append(result);stats.append({'camera':cam,'valid_depth_fraction':float(valid.mean()),'triangles':faces})
        nearest=np.min(np.stack(distances),axis=0)
        support=[s['camera'] for s,t in zip(stats,distances) if np.isfinite(nearest[0]) and t[0]<=nearest[0]+.04]
        return nearest,support,stats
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
        if row[0]!=1 or not np.isfinite(row[1:4]).all() or not np.isfinite(row[5:8]).all() or np.linalg.norm(row[5:8])<=1e-8:
            return reject('invalid_gaze_ray')
        if not np.isfinite(row[[4,8]]).all() or abs(row[4]-1)>1e-4 or abs(row[8])>1e-4:return reject('invalid_gaze_homogeneous_coordinates')
        if str(ts) not in self.pv:return reject('missing_exact_PV_pose')
        pv=self.pv[str(ts)]
        if not np.isfinite(np.asarray(pv[1:19],float)).all():return reject('invalid_PV_pose')
        rgb=self.idx['rgb'].get(key,{});depth=self.idx['depth'].get(key,{})
        shared=sorted(set(rgb)&set(depth));cams=[cam for cam in shared if cam in self.cameras]
        if not cams:return reject('no_synchronized_calibrated_RGBD')
        base.update(exo_rgb_members={c:rgb[c][-1] for c in cams},exo_depth_members={c:depth[c][-1] for c in cams},
                    unpaired_rgb_cameras=sorted(set(rgb)-set(depth)),unpaired_depth_cameras=sorted(set(depth)-set(rgb)),
                    uncalibrated_paired_cameras=sorted(set(shared)-set(cams)))
        origin=trans(row[1:4][None],self.T)[0];direction=unit(self.T[:3,:3]@unit(row[5:8]))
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
        return clean(base)

def filter_points(recorded,surface,perturbed):
    reference=surface if surface is not None else recorded
    deltas=[float(np.linalg.norm(np.asarray(p)-reference)) if p is not None and reference is not None else None for p in perturbed]
    valid=[x for x in deltas if x is not None];jumps=sum(x>.1 for x in valid)
    gap=float(np.linalg.norm(np.asarray(recorded)-surface)) if recorded is not None and surface is not None else None
    reasons=[]
    if reference is None:reasons.append('neither_recorded_nor_surface')
    if gap is not None and gap>=.1:reasons.append('recorded_surface_gap_ge_0.1m')
    if valid and jumps*2>len(valid):reasons.append('majority_perturbed_hits_jump_gt_0.1m')
    category='both' if recorded is not None and surface is not None else 'recorded_only' if recorded is not None else 'surface_only' if surface is not None else 'neither'
    keep=not reasons;target=(recorded if recorded is not None else surface) if keep else None
    return {'keep':keep,'category':category,'recorded_surface_gap_m':gap,'rejection_reasons':reasons,
        'primary_rejection_reason':reasons[0] if reasons else None,'gaze_gt_master_m':target,
        'gaze_gt_source':('recorded_distance' if recorded is not None else 'sensor_surface_intersection') if keep else None,
        'stability_reference':'surface' if surface is not None else 'recorded' if recorded is not None else None,
        'valid_perturbation_hits':len(valid),'missing_perturbation_hits':len(perturbed)-len(valid),'jump_count':jumps,
        'stability_evidence':'unavailable' if not valid else 'limited' if len(valid)<5 else 'available',
        'individual_human_verified':False,'_deltas':deltas,'_jumps':[x>.1 if x is not None else None for x in deltas]}

def verify_protocol():
    p=json.loads((OUT/'protocol.json').read_text())
    if p['policy']!=POLICY:raise ValueError('policy changed after prepare')
    for name,h in p['source_sha256'].items():
        if digest(SCRIPT.parent/name)!=h:raise ValueError('source changed after prepare: '+name)
    for name,stat in p['archive_stats'].items():
        s=(ARCH/name).stat()
        if s.st_size!=stat['bytes'] or s.st_mtime_ns!=stat['mtime_ns']:raise ValueError('archive changed '+name)
    return p

def process_recording(index):
    verify_protocol();names=json.loads((OUT/'recordings.json').read_text());rec=names[index]
    dest=OUT/'recordings'/rec;dest.mkdir(parents=True,exist_ok=True)
    if (dest/'complete.json').exists():print('ALREADY_COMPLETE',rec);return
    ctx=Recording(rec);start=time.monotonic();info=ctx.idx['info'];first,last=int(info['start_frame']),int(info['end_frame'])
    path=dest/'audit.jsonl';existing={}
    if path.exists():
        with path.open('rb+') as f:
            while True:
                pos=f.tell();line=f.readline()
                if not line:break
                if not line.endswith(b'\n'):
                    f.truncate(pos);break
                try:row=json.loads(line)
                except json.JSONDecodeError:
                    f.truncate(pos);break
                if row['frame'] in existing:raise ValueError('duplicate resumed frame')
                existing[row['frame']]=row
    counts=Counter('retained' if x['keep'] else x['primary_rejection_reason'] for x in existing.values())
    errors=[];done=len(existing)
    with path.open('a') as f:
        for fid in range(first,last+1):
            if fid in existing:continue
            # Unexpected I/O/geometry errors fail the task; do not masquerade as rejected data.
            try:row=ctx.process(fid)
            except Exception as e:
                save(dest/'status.json',{'status':'failed','frame':fid,'error_type':type(e).__name__,'error':str(e),'done':done});raise
            f.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n');done+=1
            counts['retained' if row['keep'] else row['primary_rejection_reason']]+=1
            if done%100==0:
                f.flush();save(dest/'status.json',{'status':'running','done':done,'expected':last-first+1,'counts':counts,'seconds':time.monotonic()-start,'updated_utc':now()})
                print('PROGRESS',rec,done,last-first+1,dict(counts),round(time.monotonic()-start,1),flush=True)
    ctx.close()
    if done!=last-first+1:raise AssertionError('incomplete official frame coverage')
    save(dest/'complete.json',{'status':'complete','recording':rec,'frames':done,'counts':counts,'seconds_this_run':time.monotonic()-start,'completed_utc':now(),'audit_sha256':digest(path),'protocol_sha256':digest(OUT/'protocol.json')})
    print('RECORDING_COMPLETE',rec,done,dict(counts),flush=True)

def regression():
    verify_protocol();cases=json.loads((ROOT/'outputs/egobody_target_review_20261017/cases.json').read_text())
    oldfilter={x['case_id']:x for x in json.loads((ROOT/'outputs/egobody_target_filter_20261018/filter_manifest.json').read_text())}
    contexts={};details=[];maxdiff=0;started=time.monotonic()
    for old in cases:
        rec=old['recording']
        if rec not in contexts:contexts[rec]=Recording(rec)
        new=contexts[rec].process(old['frame']);ref=oldfilter[old['case_id']]
        assert new['keep']==ref['keep'],(new['case_id'],'keep mismatch')
        assert new['category']==ref['category']
        assert new['valid_perturbation_hits']==ref['valid_perturbation_hits']
        assert new['jump_count']==ref['jump_count']
        for field in ['recorded_point_master_m','recovered_point_master_m']:
            a,b=new[field],old[field];assert (a is None)==(b is None)
            if a is not None:
                err=math.dist(a,b);maxdiff=max(maxdiff,err);assert err<1e-5,(new['case_id'],field,err)
        for a,b in zip(new['perturbation'],old['perturbation']['rays']):
            p,q=a['point_master_m'],b['point_master_m'];assert (p is None)==(q is None)
            if p is not None:
                err=math.dist(p,q);maxdiff=max(maxdiff,err);assert err<1e-5,(new['case_id'],'perturbation',err)
        if new['keep'] and new['recorded_point_master_m'] is not None:assert new['gaze_gt_master_m']==new['recorded_point_master_m']
        details.append({'case_id':new['case_id'],'keep':new['keep'],'source':new['gaze_gt_source']})
        print('REGRESSION',new['case_id'],new['keep'],flush=True)
    for c in contexts.values():c.close()
    # Explicit threshold, missing-support and majority semantics.
    a=np.zeros(3);pert=[a.copy() for _ in range(8)]
    assert filter_points(a,np.array([.099,0,0]),pert)['keep']
    assert not filter_points(a,np.array([.1,0,0]),pert)['keep']
    assert filter_points(a,None,[None]*8)['stability_evidence']=='unavailable'
    assert not filter_points(None,None,[None]*8)['keep']
    assert filter_points(a,a,[np.array([.2,0,0])]*4+pert[:4])['keep']
    assert not filter_points(a,a,[np.array([.2,0,0])]*5+pert[:3])['keep']
    result={'status':'passed','pilot_cases':30,'retained':sum(x['keep'] for x in details),'max_coordinate_difference_m':maxdiff,'seconds':time.monotonic()-started,'filter_boundary_tests':6,'cases':details}
    save(OUT/'regression.json',result);print('REGRESSION_PASSED',json.dumps({k:v for k,v in result.items() if k!='cases'}),flush=True)

def aggregate():
    protocol=verify_protocol();names=json.loads((OUT/'recordings.json').read_text())
    missing=[n for n in names if not (OUT/'recordings'/n/'complete.json').exists()]
    if missing:
        save(OUT/'status.json',{'status':'incomplete','missing_recordings':missing,'completed_recordings':len(names)-len(missing)});raise RuntimeError(f'{len(missing)} recordings incomplete')
    counts=Counter();categories=Counter();sources=Counter();stability=Counter();scenes=defaultdict(Counter);splits=defaultdict(Counter)
    gaps=[];allgaps=[];total=0;retained=0;well_observed=0;retained_recordings=set();retained_scenes=set()
    handles={s:(OUT/f'gaze_gt_{s}.jsonl.tmp').open('w') for s in ['train','val','test']}
    audit=(OUT/'all_frames_audit.jsonl.tmp').open('w');accepted=(OUT/'gaze_gt_all.jsonl.tmp').open('w');robust=(OUT/'gaze_gt_stability_observed.jsonl.tmp').open('w')
    for rec in names:
        p=OUT/'recordings'/rec/'audit.jsonl';complete=json.loads((p.parent/'complete.json').read_text())
        assert digest(p)==complete['audit_sha256'];assert complete['protocol_sha256']==digest(OUT/'protocol.json')
        idx=load_index(rec);expected=set(range(int(idx['info']['start_frame']),int(idx['info']['end_frame'])+1));seen=set()
        with p.open() as f:
            for line in f:
                x=json.loads(line);fid=x['frame'];assert fid in expected and fid not in seen;seen.add(fid)
                total+=1;audit.write(line);scene,split=x['scene'],x['split'];scenes[scene]['input']+=1;splits[split]['input']+=1
                if x.get('recorded_surface_gap_m') is not None:allgaps.append(x['recorded_surface_gap_m'])
                if not x['keep']:
                    reason=x['primary_rejection_reason'];counts[reason]+=1;scenes[scene]['rejected']+=1;splits[split]['rejected']+=1;continue
                assert x['gaze_gt_master_m'] is not None and all(math.isfinite(v) for v in x['gaze_gt_master_m'])
                assert x['recorded_surface_gap_m'] is None or x['recorded_surface_gap_m']<.1
                if x['recorded_point_master_m'] is not None:assert x['gaze_gt_master_m']==x['recorded_point_master_m'] and x['gaze_gt_source']=='recorded_distance'
                retained+=1;retained_recordings.add(rec);retained_scenes.add(scene)
                categories[x['category']]+=1;sources[x['gaze_gt_source']]+=1;stability[x['stability_evidence']]+=1
                scenes[scene]['retained']+=1;scenes[scene][x['category']]+=1;splits[split]['retained']+=1
                accepted.write(line);handles[split].write(line)
                if x['stability_evidence']=='available':robust.write(line);well_observed+=1
                if x['recorded_surface_gap_m'] is not None:gaps.append(x['recorded_surface_gap_m'])
        assert seen==expected
    for f in [audit,accepted,robust,*handles.values()]:f.close();p=Path(f.name);p.replace(p.with_suffix(''))
    assert total==protocol['official_frame_count'] and retained+sum(counts.values())==total
    def stats(a):return {'n':len(a),'mean_m':float(np.mean(a)) if a else None,'median_m':float(np.median(a)) if a else None,'max_m':max(a) if a else None}
    summary={'status':'complete','completed_utc':now(),'recordings':len(names),'scenes':len(scenes),'official_frames':total,
        'retained':retained,'retained_fraction_of_official_frames':retained/total,'retained_categories':categories,'gt_sources':sources,
        'retained_recordings':len(retained_recordings),'retained_scene_count':len(retained_scenes),'retained_scene_ids':sorted(retained_scenes),
        'stability_evidence_retained':stability,'stability_observed_subset':well_observed,'sequential_rejections':counts,
        'paired_gap_before_filter':stats(allgaps),'paired_gap_after_filter':stats(gaps),'per_scene':dict(scenes),'official_splits':dict(splits),
        'unit':'m','coordinate_frame':'master_Kinect_RGB_per_recording','policy':POLICY,'regression':json.loads((OUT/'regression.json').read_text()),
        'protocol_sha256':digest(OUT/'protocol.json')}
    save(OUT/'summary.json',summary);save(OUT/'status.json',{'status':'complete','official_frames':total,'retained':retained,'completed_recordings':len(names),'completed_utc':now()})
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,4.8),layout='constrained');ax.hist(np.asarray(gaps)*100,bins=np.arange(0,11,1),color='#3274a1')
    ax.set(xlabel='Recorded-to-surface gap (cm)',ylabel='Retained moments',title=f'EgoBody: both points after filtering (n={len(gaps)})')
    fig.savefig(OUT/'agreement_histogram.png',dpi=160);plt.close(fig)
    lines=['# EgoBody 全量 3D gaze GT','',f'已完成 {len(names)} 段录制、{len(scenes)} 个场景、{total} 个官方范围内帧号；保留 {retained} 个时刻。','',
        '两点同时存在且差距严格小于 10 cm 时使用记录点；只有一种落点时使用该点。多数有效扰动落点跳变超过 10 cm 则剔除。',
        '单位为米，主坐标系为每段录制的 master Kinect RGB。保留官方 train/val/test 划分。','',
        f'保留类别：{dict(categories)}；GT 来源：{dict(sources)}。',f'稳定性证据：{dict(stability)}。缺少扰动交点不等于稳定，所有主清单保留原规则的标志；另提供稳定性有至少5次有效交点的子清单。','',
        '| 场景 | 官方帧号 | 保留 | 仅记录 | 仅表面 | 两者都有 |','|---|---:|---:|---:|---:|---:|']
    for scene,c in sorted(scenes.items()):lines.append(f"| {scene} | {c['input']} | {c['retained']} | {c['recorded_only']} | {c['surface_only']} | {c['both']} |")
    lines+=['','## 顺序剔除原因','']+[f'- {k}: {v}' for k,v in counts.items()]
    lines+=['','## 文件','', '- gaze_gt_all.jsonl：最终保留时刻和GT，含记录点、恢复点、扰动和原ZIP图像路径。',
        '- gaze_gt_train.jsonl / gaze_gt_val.jsonl / gaze_gt_test.jsonl：官方划分。',
        '- all_frames_audit.jsonl：全部官方帧号，含缺输入和剔除原因。',
        '- gaze_gt_stability_observed.jsonl：原规则通过且至少5次有效扰动交点的子清单。',
        '- summary.json / protocol.json / regression.json：统计、锁定规则和30例回归核验。',
        '', '全量自动筛选通过不表示逐例经过人工复核；表面恢复使用同步实测深度，两类点共享官方眼动射线。原始数据和30例历史结果未覆盖。']
    (OUT/'report.md').write_text('\n'.join(lines)+'\n')
    print('ALL_COMPLETE',total,retained,dict(categories),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','regression','recording','aggregate']);p.add_argument('--index',type=int)
    a=p.parse_args();cv2.setNumThreads(1)
    if a.stage=='prepare':prepare()
    elif a.stage=='regression':regression()
    elif a.stage=='recording':process_recording(a.index)
    else:aggregate()
if __name__=='__main__':main()
