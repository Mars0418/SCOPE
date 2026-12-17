"""EgoBody (egobody-wearer-holdout-10room-v1, train/val/test 76,117/17,058/31,582, all frames) for C0500.
Eye = HoloLens device head position (row eye_device_master_m), coordinates master-Kinect RGB axes in cm, for input,
candidates, loss and evaluation. Target = Kinect-surface GT (label only). Six-slot interface: master, sub_1..sub_4, slot 5 dummy.
Reused (not recomputed): per-view pretrained-GaT vectors on the current 37.5 cm proxy head box from
person_candidate_gated_v1/full_v1/person_inputs/EgoBody (world axes, raw magnitude kept; exact rotations of the raw GaT
output), and the per-frame SigLIP2 SIGZ store. Raw GaT is recovered by inverting those rotations and fused with the
unchanged W1 rule (cvgte.w_series.fuse_views, r0 = median train raw norm).
New here: per-view depth raster (z-buffer of ALL measured-depth pixels of all Kinects into each RGB camera, as in PCG, at
RH x RW, restricted to the undistortion-supported RGB area), candidate cloud (every STRIDE-th depth pixel in both axes of
every Kinect), radial interval [.03 S, P95 of full-cloud distance], WSE400 ('all') and ray ('ray') candidates.
python -m experiments.c0500_ray_v1.egobody manifest | fuse SHARD NSHARD NPROC | sigma | prep SHARD NSHARD NPROC | finalize"""
import sys,json,time,hashlib,collections
from functools import lru_cache
import numpy as np,cv2
from .common import *
G=OUT/'inputs/EgoBody';FOLD='wearer10';CACHE=G/FOLD/'cache'
# depth rasters (~19 GB) on gpu09/disk2 (personal path also used for SigLIP2); disk1 had 53 GB free. 30 GB + 1 GB kept free on both.
DEPTH=Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project/outputs/c0500_ray_v1/inputs/EgoBody/wearer10/depth');RESERVE=31*2**30
def space_ok():
    import shutil
    return all(shutil.disk_usage(p).free>RESERVE for p in ['/mnt/gpu09/disk1','/mnt/gpu09/disk2'])
PCG=ROOT/'outputs/person_candidate_gated_v1/full_v1'
CAMS=['master','sub_1','sub_2','sub_3','sub_4'];V=6;W0,H0=1920,1080;RW,RH=256,192;STRIDE=4
# 2026-11-05: only R6 (ray pool) is run on EgoBody; frames prepared after this date skip the WSE400 'all' pool (R0), which took
# ~2.7 of ~3.8 s per frame. The first ~79k frames also carry 'all'. R0 on EgoBody needs an extra 'all' pass.
POOLS=['ray']
COUNTS={'train':76117,'val':17058,'test':31582}
def pcg_path(sid):return PCG/'person_inputs/EgoBody'/(hashlib.sha256(sid.encode()).hexdigest()[:24]+'.npz')
def unit(v):v=np.asarray(v,float);return v/np.linalg.norm(v)

def build_manifest():
    from experiments.egobody_storage_v1.dataset import rows as srows
    out=[]
    for split in ['train','val','test']:
        for r in srows(split):
            assert r['split']==split and r['split_protocol_version']=='egobody-wearer-holdout-10room-v1'
            views={}
            for cam,v in r['views'].items():
                g=v['gaze_target'];u=g.get('uv_undistorted_px')
                views[cam]=dict(head_valid=bool(v['head']['input_valid']),
                    target_uv=None if u is None else [u[0]/v['image_wh_px'][0],u[1]/v['image_wh_px'][1]],
                    target_in=bool(g['effective_in_frame']) and u is not None,inout=int(v['target_inout']),image_wh=v['image_wh_px'])
            out.append(dict(sample_id=r['sample_id'],split=split,recording=r['recording'],room=r['room'],frame=r['frame'],
                eye_cm=[x*100 for x in r['eye_device_master_m']],target_cm=[x*100 for x in r['target_xyz_m']],target_valid=bool(r['target_valid']),
                exo_rgb_members=r['exo_rgb_members'],exo_depth_members=r['exo_depth_members'],views=views,wearer_id=r['wearer_id']))
    c=collections.Counter(r['split'] for r in out);assert dict(c)==COUNTS,c
    assert len({r['sample_id'] for r in out})==len(out)
    pcg={json.loads(l)['sample_id'] for l in open(PCG/'manifests/EgoBody/wearer10/rows.jsonl')}
    assert pcg=={r['sample_id'] for r in out},'PCG GaT manifest differs from the current split'
    missing=[r['sample_id'] for r in out if not pcg_path(r['sample_id']).exists()];assert not missing,missing[:5]
    G.mkdir(parents=True,exist_ok=True)
    with open(G/'manifest.jsonl','w') as f:
        for r in out:f.write(json.dumps(r)+'\n')
    write(G/'manifest_summary.json',dict(frames=dict(c),recordings={s:len({r['recording'] for r in out if r['split']==s}) for s in COUNTS},
        views=sum(len(r['views']) for r in out),split='egobody-wearer-holdout-10room-v1',stride=1,utc=now()))
@lru_cache(maxsize=1)
def rows():return [json.loads(l) for l in open(G/'manifest.jsonl')]

def pcg(sid):
    with np.load(pcg_path(sid)) as z:return {k:z[k] for k in ['K','RT','image_hw','view_mask','eye_xyz_cm','scene_scale_cm','head_bbox_norm','head_valid','gat_vector_world','gat_valid']}
def views6(row,p):
    """Full-resolution undistorted-pixel views (distortion already removed; box = PCG clipped 37.5 cm box)."""
    out=[]
    for j in range(V):
        K=p['K'][j].astype(float).copy();K[0]*=W0/p['image_hw'][j][1];K[1]*=H0/p['image_hw'][j][0]
        box=(p['head_bbox_norm'][j]*[W0,H0,W0,H0]).tolist() if p['head_valid'][j] else None
        out.append(dict(camera=CAMS[j] if j<5 else 'dummy',width=W0,height=H0,head_bbox_xyxy=box,K=K.tolist(),distortion=[]))
    return out
def raw_gat(views,p):
    """Invert world = R^T lookat(crop centre) GAT_BASIS raw  ->  raw camera-crop GaT vector (exact, magnitude kept)."""
    from cvgte.direction_lookat import lookat_rotation,crop_centre_ray,GAT_BASIS
    ids=np.flatnonzero(p['gat_valid']);raw=[]
    for i in ids:
        M=p['RT'][i][:,:3].astype(float).T@lookat_rotation(crop_centre_ray(views[i]))@GAT_BASIS
        raw.append(np.linalg.solve(M,p['gat_vector_world'][i].astype(float)))
    return ids,np.asarray(raw)
def RT6(p):
    RT=p['RT'].astype(np.float32).copy()
    for j in np.flatnonzero(~p['view_mask']):RT[j]=0;RT[j,:,:3]=np.eye(3);RT[j,2,3]=-1e7   # absent slot: every point behind it
    return RT
_R={}
def fuse(row):
    from cvgte import w_series as w1
    sid=row['sample_id'];p=pcg(sid);eye=np.asarray(row['eye_cm'],float)
    assert np.allclose(p['eye_xyz_cm'],eye,atol=1e-3),'eye mismatch'
    assert [CAMS[j] for j in np.flatnonzero(p['view_mask'])]==[c for c in CAMS if c in row['views']],'view set mismatch'
    assert all(p['head_valid'][CAMS.index(c)]==v['head_valid'] for c,v in row['views'].items())
    vs=views6(row,p);ids,raw=raw_gat(vs,p);norms=np.linalg.norm(raw,axis=1)
    g,detail,cancel=w1.fuse_views(vs,raw,p['gat_valid'],RT6(p),eye,norms,_R['r0'])
    # world vectors re-derived through fuse_views must equal the stored PCG ones (rotation check)
    err=max(float(np.degrees(np.arccos(np.clip(unit(d['direction_world'])@unit(p['gat_vector_world'][d['camera_index']]),-1,1)))) for d in detail)
    return dict(sample_id=sid,split=row['split'],direction_world=np.asarray(g).tolist(),detail=detail,cancellation=cancel,
        rotation_check_deg=err,initial_angle_deg=float(np.degrees(np.arccos(np.clip(unit(g)@unit(np.asarray(row['target_cm'])-eye),-1,1)))))
def compute_r0():
    n=[]
    for r in rows():
        if r['split']!='train':continue
        p=pcg(r['sample_id']);n+=np.linalg.norm(p['gat_vector_world'][p['gat_valid']],axis=1).tolist()
    write(G/'r0.json',dict(r0=float(np.median(n)),views=len(n),split='train only (all input-valid head views)',utc=now()))

@lru_cache(maxsize=64)
def rgb_support(recording,cam):
    from experiments.egobody_storage_v1.dataset import calibration
    a=calibration(recording)['cameras'][cam];K=np.asarray(a['rgb_K'],float).copy();K[0]*=RW/W0;K[1]*=RH/H0
    mx,my=cv2.initUndistortRectifyMap(K,np.asarray(a['rgb_distortion'],float),None,K,(RW,RH),cv2.CV_32FC1)
    return (mx>=0)&(mx<RW-1)&(my>=0)&(my<RH-1)
def clouds(row,full_cloud=True):
    """(full cloud, candidate cloud) in cm; full = every valid measured-depth pixel, candidate = every STRIDE-th pixel."""
    from experiments.egobody_storage_v1.dataset import read_depth,_rays,calibration
    full,sub=[],[]
    for cam in row['exo_depth_members']:
        d=read_depth(row,cam);h,w=d.shape;xyz=_rays(row['recording'],cam,h,w)*d[...,None]
        T=np.asarray(calibration(row['recording'])['cameras'][cam]['depth_to_master']);valid=np.isfinite(d)&(d>=.1)&(d<=8.)
        if full_cloud:full.append(xyz[valid]@T[:3,:3].T+T[:3,3])
        s=np.zeros_like(valid);s[::STRIDE,::STRIDE]=True;sub.append(xyz[valid&s]@T[:3,:3].T+T[:3,3])
    return ((np.concatenate(full)*100).astype(np.float32) if full_cloud else None),(np.concatenate(sub)*100).astype(np.float32)

# ---- Rayleigh ray candidates (pool 'rayR', 2026-11-05, Mars): same first-visible-hit ray rule as 'ray', theta ~ Rayleigh with
# sigma = train median initial-direction error / 1.1774; sidecar G/wearer10/rayR, built from the stored cache + depth raster.
RAYR=G/FOLD/'rayR'
def prep_rayR(row):
    from cvgte.w3_candidate_study import input_mask
    from . import candidates as cand
    sid=row['sample_id'];rec=dict(sample_id=sid)
    try:
        with np.load(CACHE/key(sid)) as z:c={k:z[k] for k in ['eye_xyz','direction_world','distance_interval_m','scene_scale_m','K','RT','image_hw']}
        with np.load(DEPTH/key(sid)) as z:d=z['depth_cm'].astype(np.float32)
        _,sub=clouds(row,full_cloud=False)
        pts,src,meta=cand.ray_select(sub,c['eye_xyz'].astype(float),c['direction_world'].astype(float),c['distance_interval_m'],float(c['scene_scale_m']),sid,_R['sigma_rayleigh'],law='rayleigh')
        a=dict(K=c['K'],RT=c['RT'],image_hw=c['image_hw'],depth_m=d,depth_valid=d>0)
        mk=input_mask(pts,a) if len(pts) else np.zeros(0,bool)
        q=RAYR/key(sid);t=q.with_suffix('.tmp.npz');np.savez(t,points_rayR=pts.astype(np.float32),mask_rayR=mk);t.replace(q)
        rec['rayR']=dict(selected=int(len(pts)),supported=int(mk.sum()),usable=bool(mk.any()));rec['rayR_meta']=meta
    except Exception as e:rec['rayR']=dict(usable=False);rec['error']=repr(e)[:300]
    return rec
def raster_geometry(row,p,cloud):
    K=p['K'].astype(np.float32).copy();K[:,0]*=RW/p['image_hw'][:,1:2];K[:,1]*=RH/p['image_hw'][:,0:1]
    RT=RT6(p);depth=np.zeros((V,RH,RW),np.float32)
    for j in np.flatnonzero(p['view_mask']):
        cam=cloud@RT[j][:,:3].T+RT[j][:,3];z=cam[:,2];pix=cam@K[j].T
        with np.errstate(divide='ignore',invalid='ignore'):uv=pix[:,:2]/pix[:,2:]
        good=(z>0)&np.isfinite(uv).all(-1)&(uv[:,0]>=0)&(uv[:,0]<RW)&(uv[:,1]>=0)&(uv[:,1]<RH)
        xy=np.floor(uv[good]).astype(int);d=np.full(RH*RW,np.inf,np.float32);np.minimum.at(d,xy[:,1]*RW+xy[:,0],z[good]);d=d.reshape(RH,RW)
        depth[j]=np.where(np.isfinite(d)&rgb_support(row['recording'],CAMS[j]),d,0)
    return dict(K=K,RT=RT,image_hw=np.tile([RH,RW],(V,1)).astype(np.float32),depth_m=depth,depth_valid=depth>0)
def prep(row):
    from cvgte import factorial_inputs as fi
    from cvgte.w7_inputs import local_frame
    from cvgte.w3_candidate_study import input_mask
    from . import candidates as cand
    sid=row['sample_id'];rec=dict(sample_id=sid,split=row['split'],recording=row['recording'],usable=False,reason=None,eye_source='HoloLens device head position')
    try:
        f=_R['fused'][sid];p=pcg(sid);eye=np.asarray(row['eye_cm'],float);direction=np.asarray(f['direction_world'],float)
        full,sub=clouds(row)
        if not len(sub):rec['reason']='empty_depth';return rec
        S=float(p['scene_scale_cm']);interval=np.array([.03*S,float(np.percentile(np.linalg.norm(full-eye,axis=1),95))],np.float32)
        a=raster_geometry(row,p,full)
        cond=fi.head_condition(dict(views=views6(row,p)),eye.astype(np.float32),direction,a['RT'],f['detail'])
        cond['local_frame']=local_frame(direction,a['RT'][p['view_mask']])   # camera-up frame from the real cameras only
        out=dict(cond,eye_xyz=eye.astype(np.float32),scene_scale_m=np.float32(S),distance_interval_m=interval,direction_world=direction.astype(np.float32),
                 K=a['K'],RT=a['RT'],image_hw=a['image_hw'],view_mask=p['view_mask'])
        rec.update(scale_cm=S,interval=interval.tolist(),full_points=int(len(full)),candidate_cloud_points=int(len(sub)))
        for pool in POOLS:
            if pool=='all':
                ids=cand.in_interval(sub,eye,interval);pts,src,meta=cand.select(sub,ids,eye,direction,interval,S,sid);rec['pool']=int(len(ids))
            else:pts,src,meta=cand.ray_select(sub,eye,direction,interval,S,sid,_R['sigma_deg']);rec['ray_meta']=meta
            mk=input_mask(pts,a) if len(pts) else np.zeros(0,bool)
            out[f'points_{pool}']=pts.astype(np.float32);out[f'mask_{pool}']=mk
            rec[pool]=dict(selected=int(len(pts)),supported=int(mk.sum()),usable=bool(mk.any()))
        q=CACHE/key(sid);t=q.with_suffix('.tmp.npz');np.savez(t,**out);t.replace(q)
        q=DEPTH/key(sid);t=q.with_suffix('.tmp.npz');np.savez_compressed(t,depth_cm=a['depth_m'].astype(np.float16));t.replace(q)
        rec['usable']=True
    except Exception as e:rec['reason']='error: '+repr(e)[:300]
    return rec

# ---- batch-time access (used by data.py) ----
@lru_cache(maxsize=1)
def by_id():return {r['sample_id']:r for r in rows()}
def geometry(row,c):
    from experiments.egobody_storage_v1.dataset import semantic
    with np.load(DEPTH/key(row['sample_id'])) as z:d=z['depth_cm'].astype(np.float32)
    sem,_=semantic(row);s=np.zeros((V,)+sem.shape[1:],np.float32);s[:len(sem)]=sem
    return dict(K=c['K'],RT=c['RT'],image_hw=c['image_hw'],depth_m=d,depth_valid=d>0),s
def label(row):
    uv=np.zeros((V,2));lv=np.zeros(V,bool);io=np.zeros(V);iv=np.zeros(V,bool)
    for cam,v in row['views'].items():
        j=CAMS.index(cam);iv[j]=True;io[j]=v['inout']
        if v['target_in'] and v['target_uv'] is not None and np.isfinite(v['target_uv']).all():uv[j]=v['target_uv'];lv[j]=True
    return dict(sample_id=row['sample_id'],split=row['split'],uv=uv.tolist(),location_valid=lv.tolist(),inout=io.tolist(),inout_valid=iv.tolist(),
        target_xyz=row['target_cm'],target_valid=row['target_valid'],common_localization=row['target_valid'])
@lru_cache(maxsize=1)
def labels():return {r['sample_id']:label(r) for r in rows() if r['split'] in ['train','val']}

def _pool(fn,items,npr,chunk):
    from multiprocessing import Pool
    with Pool(npr) as p:return p.map(fn,items,chunksize=chunk)
if __name__=='__main__':
    st=sys.argv[1]
    if st=='manifest':build_manifest()
    elif st=='r0':compute_r0()
    elif st=='fuse':
        sh,n,npr=map(int,sys.argv[2:5]);_R.update(load(G/'r0.json'));t=time.time()
        recs=_pool(fuse,rows()[sh::n],npr,64)
        with open(G/f'fused_{sh:02d}.jsonl','w') as fp:
            for r in recs:fp.write(json.dumps(r)+'\n')
        print('fuse',sh,len(recs),'max rotation check deg',max(r['rotation_check_deg'] for r in recs),round(time.time()-t),flush=True)
    elif st=='sigma':
        import glob
        recs=[json.loads(l) for f in sorted(glob.glob(str(G/'fused_*.jsonl'))) for l in open(f)]
        assert len(recs)==sum(COUNTS.values()) and len({r['sample_id'] for r in recs})==len(recs)
        with open(G/'fused.jsonl','w') as fp:
            for r in recs:fp.write(json.dumps(r)+'\n')
        a=np.array([r['initial_angle_deg'] for r in recs if r['split']=='train'])
        s=dict(n=len(a),median=float(np.median(a)),p90=float(np.percentile(a,90)),p99=float(np.percentile(a,99)),sigma_deg=float(np.median(a)/.6745),split='train only',
            initial_angle_by_split={sp:float(np.mean([r['initial_angle_deg'] for r in recs if r['split']==sp])) for sp in COUNTS},
            max_rotation_check_deg=max(r['rotation_check_deg'] for r in recs),cancellations=sum(r['cancellation'] for r in recs),utc=now())
        write(G/'ray_sigma.json',s);print(json.dumps(s,indent=1))
    elif st=='prep':
        # contiguous blocks (same recording -> cached depth rays); only this block's rows/fused records are held in memory;
        # resumable: per-frame records appended to audit_SS.part.jsonl, finished frames skipped on restart.
        sh,n=map(int,sys.argv[2:4]);total=sum(COUNTS.values());L=-(-total//n);lo,hi=sh*L,min(total,(sh+1)*L)
        mine=[json.loads(l) for i,l in enumerate(open(G/'manifest.jsonl')) if lo<=i<hi];ids={r['sample_id'] for r in mine}
        _R['fused']={}
        for l in open(G/'fused.jsonl'):
            j=json.loads(l)
            if j['sample_id'] in ids:_R['fused'][j['sample_id']]=j
        _R['sigma_deg']=load(G/'ray_sigma.json')['sigma_deg']
        CACHE.mkdir(parents=True,exist_ok=True);DEPTH.mkdir(parents=True,exist_ok=True);t=time.time()
        part=G/f'audit_{sh:02d}.part.jsonl';done=set()
        if part.exists():done={json.loads(l)['sample_id'] for l in open(part)}
        with open(part,'a') as fp:
            for i,r in enumerate(mine):
                if r['sample_id'] in done:continue
                if not space_ok():raise RuntimeError('disk reserve reached (30 GB + 1 GB); stopping without writing')
                fp.write(json.dumps(prep(r))+'\n');fp.flush()
                if i%200==0:print('prep',sh,i,len(mine),round(time.time()-t),flush=True)
        recs=[json.loads(l) for l in open(part)];assert {r['sample_id'] for r in recs}==ids and len(recs)==len(ids)
        with open(G/f'audit_{sh:02d}.jsonl','w') as fp:
            for r in recs:fp.write(json.dumps(r)+'\n')
        print('PREP_DONE',sh,len(recs),'usable',sum(r['usable'] for r in recs),round(time.time()-t),'s',flush=True)
    elif st=='rayR':
        from . import candidates as cand
        sh,n=map(int,sys.argv[2:4]);total=sum(COUNTS.values());L=-(-total//n);lo,hi=sh*L,min(total,(sh+1)*L)
        mine=[json.loads(l) for i,l in enumerate(open(G/'manifest.jsonl')) if lo<=i<hi]
        sg=load(G/'ray_sigma.json');_R['sigma_rayleigh']=cand.rayleigh_sigma(sg['median']);RAYR.mkdir(parents=True,exist_ok=True);t=time.time()
        part=G/f'audit_rayR_{sh:02d}.part.jsonl';done=set()
        if part.exists():done={json.loads(l)['sample_id'] for l in open(part)}
        with open(part,'a') as fp:
            for i,r in enumerate(mine):
                if r['sample_id'] in done:continue
                if not space_ok():raise RuntimeError('disk reserve reached (30 GB + 1 GB); stopping without writing')
                fp.write(json.dumps(prep_rayR(r))+'\n');fp.flush()
                if i%500==0:print('rayR',sh,i,len(mine),round(time.time()-t),flush=True)
        recs=[json.loads(l) for l in open(part)];assert len({r['sample_id'] for r in recs})==len(mine)==len(recs)
        with open(G/f'audit_rayR_{sh:02d}.jsonl','w') as fp:
            for r in recs:fp.write(json.dumps(r)+'\n')
        print('RAYR_DONE',sh,len(recs),'usable',sum(r['rayR']['usable'] for r in recs),'errors',sum('error' in r for r in recs),round(time.time()-t),'s',flush=True)
    elif st=='finalize_rayR':
        import glob
        recs=[json.loads(l) for f in sorted(glob.glob(str(G/'audit_rayR_[0-9][0-9].jsonl'))) for l in open(f)]
        assert len(recs)==sum(COUNTS.values()) and len({r['sample_id'] for r in recs})==len(recs)
        with open(G/'audit_rayR.jsonl','w') as fp:
            for r in recs:fp.write(json.dumps(r)+'\n')
        sp={r['sample_id']:r['split'] for r in rows()}
        s=dict(total=len(recs),usable={k:sum(r['rayR']['usable'] for r in recs if sp[r['sample_id']]==k) for k in COUNTS},errors=sum('error' in r for r in recs),
            sigma_rayleigh_deg=load(G/'ray_sigma.json')['median']/float(np.sqrt(2*np.log(2))),law='rayleigh',utc=now())
        write(G/'prepared_rayR.json',s);print(json.dumps(s,indent=1))
    elif st=='finalize':
        import glob
        recs=[json.loads(l) for f in sorted(glob.glob(str(G/'audit_[0-9][0-9].jsonl'))) for l in open(f)]
        assert len(recs)==sum(COUNTS.values()) and len({r['sample_id'] for r in recs})==len(recs)
        with open(G/'audit.jsonl','w') as fp:
            for r in recs:fp.write(json.dumps(r)+'\n')
        s=dict(total=len(recs),usable=sum(r['usable'] for r in recs),reasons=dict(collections.Counter(r['reason'] for r in recs if not r['usable'])),
            raster=[RH,RW],candidate_stride=STRIDE,utc=now())
        for pool in ['all','ray']:s[pool]={sp:sum(bool(r['usable'] and r.get(pool,{}).get('usable')) for r in recs if r['split']==sp) for sp in COUNTS}
        write(G/'prepared.json',s);print(json.dumps(s,indent=1))
