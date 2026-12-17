"""Bounded-storage, resumable preprocessing of official EgoBody inputs."""
import argparse,hashlib,io,json,os,re,socket,subprocess,time,traceback,zipfile
from pathlib import Path
import numpy as np
from .common import *
RESERVE_BYTES=100*1024**3

def allocation():
    job=os.environ.get('SLURM_JOB_ID')
    if not job:raise RuntimeError('GPU work must run inside Slurm')
    node=os.environ.get('SLURMD_NODENAME',socket.gethostname())
    if node not in ['gpu02','gpu07']:raise RuntimeError('unauthorized experiment node '+node)
    raw=subprocess.check_output(['scontrol','show','job','-dd',job],text=True)
    fields=dict(re.findall(r'(\w+)=(\S+)',raw))
    return dict(job_id=job,node=node,job_name=fields.get('JobName'),state=fields.get('JobState'),
       physical_gpu_IDX=re.findall(r'IDX:([^)]*)',raw),allocated_tres=fields.get('AllocTRES'),
       slurm_job_gpus=os.environ.get('SLURM_JOB_GPUS'),start_time_Asia_Shanghai=fields.get('StartTime'),
       recorded_utc=now())

def write_npz(path,arrays):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.partial.'+str(os.getpid()))
    try:
        with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1,allowZip64=True) as z:
            for k,value in arrays.items():
                a=np.asarray(value)
                if a.dtype.hasobject:raise ValueError('object array '+k)
                with z.open(k+'.npy','w',force_zip64=True) as f:
                    np.lib.format.write_array(f,a,allow_pickle=False)
        tmp.replace(path)
    except BaseException:
        if tmp.exists():tmp.unlink()
        raise

def ensure_protocol():
    from .inputs import load_inputs
    from .extract import source_provenance
    entries=load_inputs()
    assert len(entries)==TOTAL
    source=extraction_sources(); signature=extraction_signature()
    completion=read_json(MANIFEST/'completed.json')
    assert completion['status']=='complete' and completion['selected_samples']==TOTAL
    manifest_hashes={}
    for split,count in COUNTS.items():
        path=MANIFEST/(split+'.jsonl')
        h=digest(path)
        assert h==completion['outputs'][path.name]
        manifest_hashes[split]=h
    model_assets=read_json(ROOT/'outputs/assets/manifest.json')['assets']
    assets={k:{f:model_assets[k].get(f) for f in ['path','sha256','bytes','status']} for k in ['dino','gat','da3','gazelle']}
    for a in assets.values():
        assert a['status']=='ready' and Path(a['path']).is_file()
        if a['bytes']:assert Path(a['path']).stat().st_size==a['bytes']
    teacher=ROOT/'outputs/selfmvgte_reproduce_v1/paper_uniform_v1/source_training/T02/paper_uniform/best_loss.pt'
    teacher_sha=digest(teacher)
    assert teacher_sha=='1c690e317c3a363106287f84a069d8e228c13d6a131f59b26b89845cc5e99d47'
    result=dict(version='egobody_selfmvgte_device_surface_v1',counts=COUNTS,total=TOTAL,
        extraction_signature=signature,extraction_sources=source,frozen_extractor=source_provenance(),manifest_sha256=manifest_hashes,
        assets=assets,teacher_checkpoint=str(teacher),teacher_sha256=teacher_sha,
        input_eye='eye_device_master_m directly; HoloLens device-head translation, master Kinect RGB metres',
        label='official target_xyz_m surface intersection, loaded separately from inputs',
        prohibited_inputs=['ray_unit_master','target_xyz_m','gaze_gt_master_m','recovered_distance_m','diagnostics_only'],
        dataset_policy='official recording split; no subsampling; no additional label filters; no input noise',
        supervision=['pseudo','gt3d'],seed=42,cache_root=str(CACHE),model_depth='DA3 predicted; measured depth only defines official GT',
        view_slots=list(CAMERAS),cache_precision='float16 semantic/depth, lossless ZIP compression; missing slots zero and masked',
        nodes=['gpu02','gpu07'],gpu_workers=16,qos='p0',reserve_free_bytes=RESERVE_BYTES)
    target=OUT/'protocol.json'
    if target.exists():
        existing=read_json(target)
        assert existing==result,'preprocessing protocol changed; review before reusing caches'
    else:atomic(target,result)
    snap=OUT/'source_snapshot'/signature;snap.mkdir(parents=True,exist_ok=True)
    for name in source:
        dst=snap/name
        if not dst.exists():dst.write_bytes((CODE/name).read_bytes())
        assert digest(dst)==source[name]
    return result

def process(pilot=False,shard=0,shards=16):
    from .inputs import load_inputs,pilot_rows
    from .extract import Extractor
    from .checks import validate_arrays
    import torch
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    torch.set_num_threads(2)
    protocol=ensure_protocol();signature=protocol['extraction_signature']
    chosen=pilot_rows() if pilot else load_inputs()[shard::shards]
    status=OUT/('pilot' if pilot else 'shards');status.mkdir(parents=True,exist_ok=True)
    tag='pilot' if pilot else f'{shard:03d}'
    alloc=allocation();atomic(status/(tag+'_allocation.json'),alloc)
    engine=Extractor();started=time.time();records=[];new_count=0;timings=[];written=0
    try:
        for index,row in enumerate(chosen):
            sid=row['sample_id'];path=cache_path(sid);meta=meta_path(sid)
            input_sha=hashlib.sha256(json.dumps(row,sort_keys=True).encode()).hexdigest()
            if path.exists() and meta.exists():
                result=read_json(meta)
                assert result['extraction_signature']==signature and result['input_sha256']==input_sha
                assert result['sample_id']==sid and result['status']=='ready'
                assert path.stat().st_size==result['cache_bytes'] and digest(path)==result['cache_sha256']
            else:
                st=os.statvfs(CACHE)
                assert st.f_bavail*st.f_frsize>RESERVE_BYTES,'cache free space below 100GiB safety reserve'
                if path.exists():
                    with np.load(path,allow_pickle=False) as z:
                        assert str(z['extraction_signature'])==signature and str(z['sample_id'])==sid
                tick=time.perf_counter()
                arrays,detail=engine.extract(row)
                validate_arrays(row,arrays)
                arrays=dict(arrays,extraction_signature=np.asarray(signature),sample_id=np.asarray(sid))
                write_npz(path,arrays)
                seconds=time.perf_counter()-tick
                result=dict(detail,status='ready',sample_id=sid,recording=row['recording'],
                    split=row.get('split'),room=row.get('room'),extraction_signature=signature,input_sha256=input_sha,
                    cache_path=str(path),cache_bytes=path.stat().st_size,cache_sha256=digest(path),
                    preprocessing_seconds=seconds,created_utc=now())
                atomic(meta,result)
                new_count+=1;timings.append(seconds);written+=result['cache_bytes']
            records.append(result)
            atomic(status/(tag+'_progress.json'),dict(status='running',done=index+1,total=len(chosen),
                new_samples=new_count,seconds=time.time()-started,new_bytes=written,last_sample_id=sid,
                mean_new_sample_seconds=float(np.mean(timings)) if timings else None,updated_utc=now()))
            if pilot or (index+1)%20==0:
                assert extraction_signature()==signature,'source modified during extraction'
                print('PREPARE',tag,index+1,len(chosen),'SECONDS',round(time.time()-started,1),flush=True)
    except BaseException as exc:
        atomic(status/(tag+'_failure.json'),dict(status='failed',sample_id=locals().get('sid'),
            completed=len(records),total=len(chosen),error=str(exc),traceback=traceback.format_exc(),updated_utc=now()))
        raise
    assert extraction_signature()==signature
    ordered=[r['sample_id'] for r in records]
    result=dict(status='complete',samples=len(records),new_samples=new_count,seconds=time.time()-started,
       bytes=sum(r['cache_bytes'] for r in records),mean_sample_bytes=float(np.mean([r['cache_bytes'] for r in records])),
       mean_new_sample_seconds=float(np.mean(timings)) if timings else None,
       extraction_signature=signature,sample_ids=ordered,allocation=alloc,completed_utc=now())
    if pilot:
        # The sample spans rooms/splits and camera counts, so use an upper size margin before full submission.
        predicted=int(result['mean_sample_bytes']*TOTAL*1.15)
        st=os.statvfs(CACHE);free=st.f_bavail*st.f_frsize
        result.update(projected_cache_bytes_with_15pct_margin=predicted,free_bytes=free,
           storage_pass=predicted+RESERVE_BYTES<free+result['bytes'],
           approximate_16gpu_hours=(result['mean_new_sample_seconds']*TOTAL/16/3600) if timings else None)
    atomic(status/(tag+'_complete.json'),result)
    print('PREPARE_COMPLETE',json.dumps(result),flush=True)

def finalize():
    from .inputs import load_inputs
    signature=extraction_signature()
    assert read_json(OUT/'protocol.json')['extraction_signature']==signature
    inputs=load_inputs();seen=set();count=0;total_bytes=0
    for i in range(16):
        s=read_json(OUT/'shards'/f'{i:03d}_complete.json')
        assert s['status']=='complete' and s['extraction_signature']==signature
        assert not seen.intersection(s['sample_ids'])
        seen.update(s['sample_ids'])
    assert seen=={x['sample_id'] for x in inputs} and len(seen)==TOTAL
    for r in inputs:
        p=cache_path(r['sample_id']);m=read_json(meta_path(r['sample_id']))
        assert m['status']=='ready' and m['sample_id']==r['sample_id']
        assert m['extraction_signature']==signature and p.stat().st_size==m['cache_bytes']
        count+=1;total_bytes+=m['cache_bytes']
    result=dict(status='complete',total=TOTAL,ready=count,failed=0,counts=COUNTS,
        extraction_signature=signature,total_cache_bytes=total_bytes,completed_utc=now())
    atomic(OUT/'full_prepared.json',result);print(json.dumps(result),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['protocol','pilot','extract','finalize'])
    p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=16);a=p.parse_args()
    if a.stage=='protocol':print(json.dumps(ensure_protocol()),flush=True)
    elif a.stage=='finalize':finalize()
    else:process(a.stage=='pilot',a.shard,a.shards)
if __name__=='__main__':main()
