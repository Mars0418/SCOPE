"""Read-only GaT angular baselines paired to frozen EgoBody interim test predictions."""
import os,sys,json,math,hashlib,datetime,time,pathlib,importlib.util,argparse
from concurrent.futures import ThreadPoolExecutor
import numpy as np
R=pathlib.Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project')
O=R/'outputs/egobody_gaze400_noh52_v1'
CAMERAS=['master','sub_1','sub_2','sub_3','sub_4']
def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def read(p): return json.loads(pathlib.Path(p).read_text())
def sha(p):
 h=hashlib.sha256()
 with pathlib.Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
 return h.hexdigest()
def save(p,v):
 p=pathlib.Path(p);t=p.with_name(p.name+'.tmp');t.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n');t.replace(p)
def unit(v):
 a=np.asarray(v,np.float64);n=np.linalg.norm(a,axis=-1,keepdims=True)
 assert np.isfinite(a).all() and (n>1e-12).all()
 return a/n
def angle(a,b):
 a=unit(a);b=unit(b)
 return float(np.degrees(np.arctan2(np.linalg.norm(np.cross(a,b)),np.dot(a,b))))
def angle_independent(a,b):
 a=[float(x) for x in a];b=[float(x) for x in b]
 d=sum(x*y for x,y in zip(a,b))/(math.sqrt(sum(x*x for x in a))*math.sqrt(sum(x*x for x in b)))
 return math.degrees(math.acos(max(-1.,min(1.,d))))
def stat(x):
 a=np.asarray(x,np.float64);assert len(a) and np.isfinite(a).all()
 return dict(n=len(a),mean=float(a.mean()),median=float(np.median(a)),p90=float(np.percentile(a,90)),
             below_10_deg_fraction=float(np.mean(a<10)),below_20_deg_fraction=float(np.mean(a<20)),
             below_30_deg_fraction=float(np.mean(a<30)))
def evaluate(interim,dest):
 start=time.time();interim=pathlib.Path(interim);dest=pathlib.Path(dest);dest.mkdir(parents=True,exist_ok=True)
 assert not (dest/'summary.json').exists()
 save(dest/'allocation.json',dict(job_id=os.environ.get('SLURM_JOB_ID'),node=os.environ.get('SLURMD_NODENAME'),
      gpu_requested=0,started_utc=now()))
 sys.path.insert(0,str(R/'src'))
 spec=importlib.util.spec_from_file_location('egobody_drop_h52',R/'src/scripts/egobody_drop_h52_20261025.py')
 adapter=importlib.util.module_from_spec(spec);spec.loader.exec_module(adapter)
 protocol=adapter.verify()
 from experiments.egobody_gaze400_v1 import inputs as inp
 from cvgte.direction_lookat import lookat_rotation
 from cvgte.w_series import smooth_weights
 manifest=read(interim/'manifest.json')
 assert manifest['protocol_sha256']==sha(O/'protocol.json')
 data={x['sample_id']:x for x in adapter.rows(O/'inputs.jsonl')}
 labels={x['sample_id']:x for x in adapter.rows(O/'labels.jsonl')}
 assignments=read(O/'splits.json')['assignment']
 sid_order=list(data)
 fold_tests={fold:{sid for sid,s in zip(sid_order,values) if s=='test'} for fold,values in assignments.items()}
 cameras=read(R/'outputs/egobody_gaze400_v1/cameras.json')
 r0=read(O/'r0.json')
 bykey={};need={};coverage={};checks={'max_angle_recompute_difference_deg':0.,
 'max_cached_vs_recomputed_W1_direction_difference_deg':0.,'max_inverse_lookat_roundtrip_difference_deg':0.}
 prediction_hashes={}
 for key in manifest['keys']:
  meta=manifest['runs'][key];fold=meta['fold'];p=interim/key/'predictions_global_mean.jsonl'
  metrics=read(interim/key/'metrics.json');assert metrics['status']=='complete'
  prediction_hashes[key]=sha(p);assert prediction_hashes[key]==metrics['predictions_sha256']
  pred=adapter.rows(p);assert len(pred)==metrics['test_total']
  assert len({x['sample_id'] for x in pred})==len(pred)
  assert {x['sample_id'] for x in pred}==fold_tests[fold]
  usable=[x for x in pred if x['status']=='predicted'];assert len(usable)==metrics['predicted']
  coverage[key]=dict(total=len(pred),predicted=len(usable),input_abstentions=len(pred)-len(usable))
  bykey[key]={x['sample_id']:x for x in usable}
  for x in usable:need.setdefault(x['sample_id'],[]).append(key)
 save(dest/'manifest.json',dict(status='running',created_utc=now(),interim_root=str(interim),
      source_sha256=sha(__file__),protocol_sha256=sha(O/'protocol.json'),
      prediction_hashes=prediction_hashes,keys=manifest['keys'],unique_samples=len(need),
      method='Read only frozen GaT caches. No inference, no checkpoint changes. Same predicted test samples and GT eye as interim C0400.',
      single_view_raw='GaT per-view unit vector with camera basis/extrinsics only; invert the cached look-at rotation using stored head crop and camera calibration.',
      single_view_lookat='Cached GaT per-view direction after input-only look-at correction, before W1 fusion.',
      fused='Exact cached fold-specific W1 direction_world used by C0400; independently recomputed from per-view direction/norm and train-only r0.',
      mean_policy='Single-view pooled is each valid view weighted equally; single-view per-frame is mean within frame then across frames. Fused/model are one value per synchronized frame.'))
 def one(sid):
  row=data[sid];rd=inp.raw_dir(row)
  with np.load(rd/'geometry.npz',allow_pickle=False) as z:
   dirs=z['direction_views'];head=z['head_valid'];rt=z['RT'];eye=z['eye_xyz'];norm=z['raw_norms']
  ids=np.flatnonzero(head);assert len(ids)>0
  meta=read(rd/'complete.json');assert meta['status']=='ready' and meta['sample_id']==sid
  views={v['slot']:v for v in meta['views']}
  gt=np.asarray(labels[sid]['target_master_m'],np.float32).astype(np.float64)
  ann=np.asarray(row['eye_annotation_master_m'],np.float64);target=gt-ann
  raw_dirs=[];corrected_dirs=[];view_records=[];roundtripmax=0.
  for v in ids:
   corrected=unit(dirs[v]);view=views[int(v)]
   K=np.asarray(cameras[row['recording']][view['camera']]['K'],np.float64)
   box=np.asarray(view['head_bbox_undistorted'],np.float64);centre=(box[:2]+box[2:])/2
   L=lookat_rotation(np.linalg.solve(K,np.r_[centre,1.]))
   rot=rt[v,:,:3].astype(np.float64)
   # Cached direction is normalize(R.T @ L @ GAT_BASIS @ normalized raw_gaze).
   # Solve rather than assuming the float32 R is perfectly orthogonal.
   camera_corrected=np.linalg.solve(rot.T,corrected)
   camera_uncorrected=L.T@camera_corrected
   raw_world=unit(rot.T@camera_uncorrected)
   roundtrip=unit(rot.T@L@camera_uncorrected)
   roundtripmax=max(roundtripmax,angle(roundtrip,corrected))
   raw_dirs.append(raw_world);corrected_dirs.append(corrected)
   view_records.append(dict(camera=CAMERAS[int(v)],raw_world_direction=raw_world.tolist(),
        corrected_world_direction=corrected.tolist(),raw_angle_deg=angle(raw_world,target),
        lookat_angle_deg=angle(corrected,target)))
  fused={}
  with np.load(inp.candidates(row),allow_pickle=False) as z:
   for key in need[sid]:
    fold=manifest['runs'][key]['fold'];fi=protocol['cached_fold_order'].index(fold)
    assert z[f'm{fi}'].any();direction=z[f'd{fi}'].astype(np.float64)
    centres=-np.einsum('vji,vj->vi',rt[ids,:,:3],rt[ids,:,3]);look=centres-eye
    look/=np.linalg.norm(look,axis=1,keepdims=True)
    alpha,_,_=smooth_weights(norm[ids],(dirs[ids]*look).sum(-1),r0[fold]['r0'])
    rec=(alpha[:,None]*dirs[ids]).sum(0)
    if np.linalg.norm(rec)<1e-8:rec=dirs[ids][int(np.argmax(alpha))]
    diff=angle(rec,direction);assert diff<1e-4,(sid,key,diff)
    pred=bykey[key][sid]
    assert np.allclose(gt,pred['target_xyz_master_m'],rtol=0,atol=1e-7)
    assert np.allclose(ann,pred['annotated_eye_xyz_master_m'],rtol=0,atol=1e-12)
    err=angle(direction,target);ind=angle_independent(direction,target)
    assert abs(err-ind)<1e-8
    modelerr=angle(np.asarray(pred['gaze_xyz_master_m'])-ann,target)
    assert abs(modelerr-pred['angular_error_degrees'])<1e-8
    fused[key]=dict(direction=direction.tolist(),angle_deg=err,model_angle_deg=modelerr,
        independent_diff=abs(err-ind),cached_diff=diff)
  return dict(sample_id=sid,room=row['room'],target_direction=unit(target).tolist(),views=view_records,
              fused=fused,roundtripmax=roundtripmax)
 records={key:[] for key in manifest['keys']}
 with (dest/'per_sample.jsonl').open('w') as fout,ThreadPoolExecutor(max_workers=2) as pool:
  for i,item in enumerate(pool.map(one,need),1):
   fout.write(json.dumps(item,ensure_ascii=False,allow_nan=False)+'\n')
   checks['max_inverse_lookat_roundtrip_difference_deg']=max(checks['max_inverse_lookat_roundtrip_difference_deg'],item['roundtripmax'])
   for key,v in item['fused'].items():
    checks['max_angle_recompute_difference_deg']=max(checks['max_angle_recompute_difference_deg'],v['independent_diff'])
    checks['max_cached_vs_recomputed_W1_direction_difference_deg']=max(checks['max_cached_vs_recomputed_W1_direction_difference_deg'],v['cached_diff'])
    records[key].append(item)
   if i%500==0 or i==len(need):
    save(dest/'progress.json',dict(done=i,total=len(need),seconds=time.time()-start,updated_utc=now()))
    print('PROGRESS',i,len(need),round(time.time()-start,1),flush=True)
 result=[]
 for key in manifest['keys']:
  rec=records[key];n=coverage[key]['predicted'];assert len(rec)==n
  raw=[v['raw_angle_deg'] for x in rec for v in x['views']]
  corrected=[v['lookat_angle_deg'] for x in rec for v in x['views']]
  gat=[x['fused'][key]['angle_deg'] for x in rec];model=[x['fused'][key]['model_angle_deg'] for x in rec]
  bycam={}
  for cam in CAMERAS:
   rr=[v for x in rec for v in x['views'] if v['camera']==cam]
   if rr:bycam[cam]=dict(raw=stat([v['raw_angle_deg'] for v in rr]),lookat=stat([v['lookat_angle_deg'] for v in rr]))
  result.append(dict(key=key,fold=manifest['runs'][key]['fold'],seed=manifest['runs'][key]['seed'],
       **coverage[key],single_view_raw_pooled_deg=stat(raw),single_view_lookat_pooled_deg=stat(corrected),
       single_view_raw_frame_mean_deg=stat([np.mean([v['raw_angle_deg'] for v in x['views']]) for x in rec]),
       single_view_lookat_frame_mean_deg=stat([np.mean([v['lookat_angle_deg'] for v in x['views']]) for x in rec]),
       gat_w1_fused_deg=stat(gat),c0400_global_mean_deg=stat(model),
       mean_improvement_deg=float(np.mean(np.asarray(gat)-np.asarray(model))),
       c0400_better_fraction=float(np.mean(np.asarray(model)<np.asarray(gat))),per_camera=bycam))
 summary=dict(status='complete',created_utc=now(),interim_root=str(interim),unique_samples=len(need),results=result,
              checks=checks,seconds=time.time()-start,source_sha256=sha(__file__),protocol_sha256=sha(O/'protocol.json'),
              per_sample_sha256=sha(dest/'per_sample.jsonl'),scope='Four selected interim test splits; same predicted samples only, not full LOSO.')
 save(dest/'summary.json',summary)
 lines=['# EgoBody GaT 原始角度基线','',
 '与 20261026T160400Z 四组 C0400 阶段性 test 使用完全相同的有效样本和标注眼点。单位：度。输入失败不纳入误差。','',
 '| 划分 | 有效/总样本 | 单视角原始 GaT 均值 | 单视角 look-at 后均值 | W1 融合均值 | W1 融合中位数 | C0400 均值 | 平均降低 |',
 '|---|---:|---:|---:|---:|---:|---:|---:|']
 for v in result:
  lines.append(f"| {v['fold']} | {v['predicted']}/{v['total']} | {v['single_view_raw_pooled_deg']['mean']:.4f} | {v['single_view_lookat_pooled_deg']['mean']:.4f} | {v['gat_w1_fused_deg']['mean']:.4f} | {v['gat_w1_fused_deg']['median']:.4f} | {v['c0400_global_mean_deg']['mean']:.4f} | {v['mean_improvement_deg']:.4f} |")
 lines+=['','单视角均值按有效视角汇总；融合和 C0400 按同步样本汇总，直接配对比较应使用后两者。',
 '原始 GaT 单视角只做坐标基变换与相机外参变换，不含 look-at 或融合；通过对已有缓存逆转确定的 look-at 旋转恢复。',
 'W1 融合方向来自 C0400 实际输入缓存，并逐样本从 GaT 视角方向、模长、训练集 r0 独立重算核验。',
 'C0400 角度来自 global_mean 点相对标注眼点的方向，不是辅助方向头。',
 'GaT 全程冻结，此基线不随 seed 或训练 epoch 改变；W1 的 r0 按 fold 使用训练集统计。',
 '源码、逐样本角度、按相机统计、覆盖量及数值核验均保存在本目录。']
 (dest/'report.md').write_text('\n'.join(lines)+'\n')
 print('COMPLETE',json.dumps(summary,ensure_ascii=False),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--interim',required=True);p.add_argument('--out',required=True);a=p.parse_args();evaluate(a.interim,a.out)
