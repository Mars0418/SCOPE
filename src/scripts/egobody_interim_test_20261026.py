"""Interim EgoBody tests: immutable validation-selected snapshots, independent outputs."""
import os,sys,json,time,datetime,pathlib,hashlib,shutil,subprocess,importlib.util,fcntl,argparse
import numpy as np
import torch
R=pathlib.Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project')
O=R/'outputs/egobody_gaze400_noh52_v1'
SELF=pathlib.Path(__file__).resolve()
PY=R/'envs/selfmvgte/bin/python'
ADAPTER=R/'src/scripts/egobody_drop_h52_20261025.py'
KEYS=['mixed_s42','seminar_d78_s43','kitchen_gfloor_s42','cab_g_benches_s43']
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def read(p):return json.loads(pathlib.Path(p).read_text())
def save(p,v):
    p=pathlib.Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_name(p.name+f'.{os.getpid()}.tmp');t.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n');t.replace(p)
def sha(p):
    h=hashlib.sha256()
    with pathlib.Path(p).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()
def adapter():
    s=importlib.util.spec_from_file_location('drop_h52',ADAPTER);a=importlib.util.module_from_spec(s);s.loader.exec_module(a);return a
def angle(a,b):
    a=np.asarray(a,np.float64);b=np.asarray(b,np.float64)
    denom=np.linalg.norm(a)*np.linalg.norm(b)
    if not np.isfinite(denom) or denom<=1e-12:return None
    return float(np.degrees(np.arctan2(np.linalg.norm(np.cross(a,b)),np.dot(a,b))))
def stat(xs):
    xs=np.asarray([v for v in xs if v is not None],np.float64)
    assert np.isfinite(xs).all()
    return dict(n=len(xs),mean=float(xs.mean()),median=float(np.median(xs)),p90=float(np.percentile(xs,90))) if len(xs) else dict(n=0,mean=None,median=None,p90=None)
def prepare():
    a=adapter();a.verify();torch.set_num_threads(2)
    root=O/'interim_tests'/datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ');root.mkdir(parents=True,exist_ok=False)
    selected=read(O/'single_seed_amendment_20261026/manifest.json')['selected_keys'];assert set(KEYS)<=set(selected)
    ph=sha(O/'protocol.json');pr=read(O/'preflight.json');assert pr['status']=='passed' and pr['protocol_sha256']==ph
    shutil.copy2(SELF,root/SELF.name)
    manifest=dict(status='snapshots_frozen',created_utc=now(),protocol_sha256=ph,source_sha256=sha(SELF),keys=KEYS,selection='Mixed representative plus validation-only selected strong/stable LOSO folds; subset is not a full LOSO estimate.',stage='interim_test_at_validation_best_snapshot',training_unchanged=True,test_never_selects_checkpoint=True,decoder='global_mean',units=dict(distance='cm',angle='degrees'),angle_primary='angle(predicted_gaze - annotated_eye, recorded_GT_gaze - annotated_eye)',angle_secondary='angle(predicted_gaze - triangulated_input_eye, recorded_GT_gaze - triangulated_input_eye)',runs={})
    for key in KEYS:
        fold,seed=key.rsplit('_s',1);seed=int(seed);d=O/fold/f'seed{seed}'/'C0400';dest=root/key;dest.mkdir()
        for attempt in range(5):
            # Trainer atomically replaces checkpoints; copy from one open inode.
            with (d/'best_3d.pt').open('rb') as inp,(dest/'best_3d_snapshot.pt').open('wb') as out:shutil.copyfileobj(inp,out)
            ck=torch.load(dest/'best_3d_snapshot.pt',map_location='cpu',weights_only=True)
            hist=read(d/'history.json');best=min(hist,key=lambda x:x['val']['distance_3d_cm'])
            if ck['epoch']==best['epoch'] and ck['val_distance_3d_cm']==best['val']['distance_3d_cm']:break
            time.sleep(.2)
        else:raise RuntimeError('checkpoint/history changed during snapshot; retry after epoch save')
        assert ck['fold']==fold and ck['seed']==seed and ck['protocol_sha256']==ph
        assert all(torch.isfinite(v).all() for v in ck['state_dict'].values() if v.is_floating_point())
        save(dest/'history_snapshot.json',hist);shutil.copy2(d/'config.json',dest/'config_snapshot.json')
        manifest['runs'][key]=dict(fold=fold,seed=seed,checkpoint_epoch=ck['epoch'],validation_3d_cm=ck['val_distance_3d_cm'],completed_training_epochs=len(hist),checkpoint_sha256=sha(dest/'best_3d_snapshot.pt'),source_checkpoint=str(d/'best_3d.pt'),training_status_at_snapshot=read(d/'run.json')['status'])
    save(root/'manifest.json',manifest);save(O/'latest_interim_test.json',dict(root=str(root),created_utc=now(),status='snapshots_frozen'))
    print('SNAPSHOT_ROOT',root,flush=True);print(json.dumps(manifest,ensure_ascii=False),flush=True)
def evaluate(root,key):
    root=pathlib.Path(root);m=read(root/'manifest.json');meta=m['runs'][key];dest=root/key
    assert sha(SELF)==m['source_sha256'] and sha(O/'protocol.json')==m['protocol_sha256']
    assert sha(dest/'best_3d_snapshot.pt')==meta['checkpoint_sha256']
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    # Independent angle checks catch sign and degree/radian mistakes.
    assert angle([1,0,0],[1,0,0])==0 and angle([1,0,0],[0,1,0])==90 and angle([1,0,0],[-1,0,0])==180
    assert angle([0,0,0],[1,0,0]) is None
    torch.set_num_threads(2)
    a=adapter();inp,run,checks=a.configure()
    with (dest/'evaluation.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (dest/'metrics.json').exists():assert read(dest/'metrics.json')['status']=='complete';return
        save(dest/'allocation.json',dict(job_id=os.environ.get('SLURM_JOB_ID'),node=os.environ.get('SLURMD_NODENAME'),job_gpu_indices=os.environ.get('SLURM_JOB_GPUS'),cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),started_utc=now()))
        ck=torch.load(dest/'best_3d_snapshot.pt',map_location='cpu',weights_only=True)
        model,_,_=run.build_model('C0400',meta['seed']);model.load_state_dict(ck['state_dict']);model=model.cuda().eval()
        data=inp.Dataset([r for r in inp.assigned(meta['fold']) if r['split']=='test'],meta['fold']);active=data.usable_indices()
        expected=read(O/'prepared.json')['counts'][meta['fold']]['test'];assert len(data.rows)==expected['total'] and len(active)==expected['usable']
        predictions={};start=time.time()
        with torch.inference_mode():
            for offset in range(0,len(active),8):
                ids=active[offset:offset+8];x,y,sids=data.batch(ids,'cuda');pred=model(x)
                dec=run.decode_prediction(pred,x,'global_mean',gamma=model.gate_gamma)
                torch.testing.assert_close(dec['gaze_xyz_m'],pred['gaze_xyz_m'],rtol=1e-5,atol=1e-5)
                assert torch.isfinite(dec['gaze_xyz_m']).all()
                xyz=dec['gaze_xyz_m'].cpu().numpy();gt=y['target_xyz'].cpu().numpy();eye=x['eye_xyz'].cpu().numpy()
                for b,index in enumerate(ids):
                    row=data.rows[int(index)];annotated=np.asarray(row['eye_annotation_master_m'],np.float64)
                    point=xyz[b].astype(np.float64);target=gt[b].astype(np.float64);estimated=eye[b].astype(np.float64)
                    distance=float(100*np.linalg.norm(point-target));original=float(100*np.linalg.norm(xyz[b]-gt[b]));assert abs(distance-original)<1e-3
                    predictions[int(index)]=dict(sample_id=row['sample_id'],room=row['room'],scene=row['scene'],status='predicted',gaze_xyz_master_m=point.tolist(),target_xyz_master_m=target.tolist(),annotated_eye_xyz_master_m=annotated.tolist(),triangulated_eye_xyz_master_m=estimated.tolist(),distance_3d_cm=distance,angular_error_degrees=angle(point-annotated,target-annotated),angular_error_triangulated_eye_degrees=angle(point-estimated,target-estimated))
                if offset%400==0 or offset+8>=len(active):
                    progress=dict(status='evaluating',done=min(offset+8,len(active)),total_usable=len(active),test_total=len(data.rows),seconds=time.time()-start,checkpoint_epoch=meta['checkpoint_epoch'],updated_utc=now())
                    save(dest/'progress.json',progress);print('TEST',key,json.dumps(progress),flush=True)
        ordered=[]
        for i,row in enumerate(data.rows):
            ordered.append(predictions.get(i,dict(sample_id=row['sample_id'],room=row['room'],scene=row['scene'],status='input_abstention',reason=inp.audit()[row['sample_id']].get('reason','no_supported_candidate'))))
        out=dest/'predictions_global_mean.jsonl'
        with out.open('w') as f:
            for row in ordered:f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
        values=list(predictions.values())
        result=dict(status='complete',stage=m['stage'],fold=meta['fold'],seed=meta['seed'],checkpoint_epoch=meta['checkpoint_epoch'],validation_3d_cm=meta['validation_3d_cm'],checkpoint_sha256=meta['checkpoint_sha256'],protocol_sha256=m['protocol_sha256'],source_sha256=m['source_sha256'],decoder='global_mean',test_total=len(ordered),predicted=len(values),input_abstentions=len(ordered)-len(values),coverage_fraction=len(values)/len(ordered),distance_3d_cm=stat([v['distance_3d_cm'] for v in values]),angular_error_degrees=stat([v['angular_error_degrees'] for v in values]),angular_error_triangulated_eye_degrees=stat([v['angular_error_triangulated_eye_degrees'] for v in values]),angle_primary=m['angle_primary'],angle_secondary=m['angle_secondary'],undefined_primary_angles=sum(v['angular_error_degrees'] is None for v in values),undefined_secondary_angles=sum(v['angular_error_triangulated_eye_degrees'] is None for v in values),predictions_sha256=sha(out),seconds=time.time()-start,completed_utc=now())
        save(dest/'metrics.json',result);save(dest/'progress.json',dict(status='complete',done=len(values),total_usable=len(active),seconds=result['seconds'],updated_utc=now()))
        print('INTERIM_TEST_COMPLETE',json.dumps(result),flush=True)
def aggregate(root):
    root=pathlib.Path(root);m=read(root/'manifest.json');results=[];missing=[]
    for key in m['keys']:
        p=root/key/'metrics.json'
        if p.exists():
            r=read(p);assert r['status']=='complete' and r['checkpoint_sha256']==m['runs'][key]['checkpoint_sha256'];results.append(r)
        else:missing.append(key)
    result=dict(status='complete' if not missing else 'incomplete',stage=m['stage'],scope=m['selection'],results=results,missing=missing,updated_utc=now())
    save(root/'summary.json',result)
    lines=['# EgoBody阶段性测试','', '固定当前验证最优权重的独立快照。主训练继续，测试结果不用于选权重或调整训练。以下仅为选取的4组，不能当作完整10折结果。','', '| 划分 | seed | 权重轮数 | 3D均值 cm | 3D中位数 cm | 角度均值 ° | 角度中位数 ° | 有效/总样本 |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in results:
        lines.append(f"| {r['fold']} | {r['seed']} | {r['checkpoint_epoch']} | {r['distance_3d_cm']['mean']:.3f} | {r['distance_3d_cm']['median']:.3f} | {r['angular_error_degrees']['mean']:.3f} | {r['angular_error_degrees']['median']:.3f} | {r['predicted']}/{r['test_total']} |")
    lines+=['','角度以同一标注眼点为起点，比较预测3D注视点与记录GT点的方向；另在各metrics.json报告以三角化眼点为共同起点的角度。3D和角度均在有预测的样本上计算，输入弃权数量单独保留。']
    (root/'report.md').write_text('\n'.join(lines)+'\n');print(json.dumps(result,ensure_ascii=False),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','evaluate','aggregate']);p.add_argument('--root');p.add_argument('--key');a=p.parse_args()
    if a.stage=='prepare':prepare()
    elif a.stage=='evaluate':evaluate(a.root,a.key)
    else:aggregate(a.root)
