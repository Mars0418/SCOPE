"""Incremental results; only complete fold/seed sets enter macro comparisons."""
import argparse,fcntl,subprocess,re
import numpy as np
from .common import *
from .evaluate import METHODS,metric,angle

def reuse():
 from . import data
 from cvgte import direction_swap_experiment as ds
 from cvgte.training import read_jsonl
 old=ROOT/'outputs/c0400_lossweight_v1/refine_lam5_lam20_20261027'
 summ=load(old/'summary.json');gf=load(old/'gfie_metrics.json')
 gt={r['sample_id']:r for r in read_jsonl(ds.V2/'evaluation_only.jsonl')}
 for cfg in [c for c in configs() if c.reuse]:
  cfg.run.mkdir(parents=True,exist_ok=True);selections={}
  for sel in ['best_3d','best_loss']:
   if cfg.dataset=='MVGT':
    z=next(x for x in summ['mvgt_runs'] if x['lambda_dir']==10 and x['fold']==cfg.fold and x['selection']==sel)
    assert sha(z['checkpoint'])==z['checkpoint_sha256']
    inputs={m:read_jsonl(Path(z['source']).parent/f'predictions_{m}.jsonl') for m in METHODS}
   else:
    z=next(x for x in gf['rows'] if x['lambda_dir']==10 and x['selection']==sel)
    assert sha(z['checkpoint'])==z['checkpoint_sha256']
    path=ROOT/'outputs/c0400_lossweight_v1/decode_compare_20261027'/f'lam10_{sel}_predictions.jsonl'
    a=read_jsonl(path)
    inputs={m:[dict(sample_id=x['sample_id'],status='predicted',initial_angle_deg=x['initial_angle_deg'],**x['methods'][m]) for x in a] for m in METHODS}
   out=cfg.run/('evaluation_'+sel);out.mkdir(parents=True,exist_ok=True)
   result=dict(checkpoint=z['checkpoint'],checkpoint_sha256=z['checkpoint_sha256'],epoch=z['epoch'],reused=True,methods={})
   for method,rs in inputs.items():
    normalized=[]
    for rec in rs:
     if rec['status']!='predicted':normalized.append(dict(sample_id=rec['sample_id'],status=rec['status']));continue
     sid=rec['sample_id']
     if cfg.dataset=='MVGT':
      lab=gt.get(sid,{});t=ds.valid_point(lab.get('target_3d',{}));e=ds.valid_point(lab.get('eye_3d',{}))
      d=data.fi.cached(cfg.fold,sid)['direction_world']
      r=dict(sample_id=sid,status='predicted',distance_3d_cm=rec.get('distance_3d'),angle_deg=rec.get('angle_degrees'),
           initial_angle_deg=angle(d,t-e) if t is not None and e is not None else None,gaze_xyz_cm=rec['gaze_xyz'])
     else:r={k:rec[k] for k in ['sample_id','status','distance_3d_cm','angle_deg','initial_angle_deg','gaze_xyz_cm']}
     normalized.append(r)
    p=out/f'predictions_{method}.jsonl';p.write_text(''.join(json.dumps(r)+'\n' for r in normalized))
    valid=[r for r in normalized if r['status']=='predicted']
    result['methods'][method]=dict(distance_3d=metric(valid,'distance_3d_cm'),angle=metric(valid,'angle_deg'),
       initial_angle=metric(valid,'initial_angle_deg'),predictions=str(p),predictions_sha256=sha(p))
    result.update(test_samples=len(normalized),predicted_samples=len(valid),abstentions=len(normalized)-len(valid))
   write(out/'metrics.json',result);selections[sel]=result
  write(cfg.run/'result.json',dict(status='complete',reused=True,source=str(cfg.reuse),config=cfg.__dict__,selections=selections,protocol_sha256=sha(OUT/'protocol.json'),utc=now()))
 print('REUSED_5_BASELINES',flush=True)

def paired_comparisons(results):
 # Same sample intersection across baseline/variant AND both seeds, separately per fold/metric.
 from functools import lru_cache
 @lru_cache(maxsize=None)
 def records(key,sel,method):
  path=results[key]['selections'][sel]['methods'][method]['predictions']
  return {r['sample_id']:r for r in map(json.loads,Path(path).read_text().splitlines()) if r['status']=='predicted'}
 rows=[]
 for dataset in ['MVGT','GFIE']:
  folds=FOLDS if dataset=='MVGT' else ['official']
  for variant in VARIANTS:
   if variant=='B0' or (variant=='M1' and dataset=='GFIE'):continue
   required=[(dataset,v,f,s) for v in ['B0',variant] for f in folds for s in SEEDS]
   if not all(k in results for k in required):continue
   for sel in ['best_3d','best_loss']:
    for method in METHODS:
     row=dict(dataset=dataset,variant=variant,selection=sel,decoder=method,metrics={})
     for metric_key in ['distance_3d_cm','angle_deg','initial_angle_deg']:
      vals={v:{s:[] for s in SEEDS} for v in ['B0',variant]};counts={}
      for fold in folds:
       rr={(v,s):records((dataset,v,fold,s),sel,method) for v in ['B0',variant] for s in SEEDS}
       ids=set.intersection(*[{sid for sid,r in rs.items() if r.get(metric_key) is not None} for rs in rr.values()])
       counts[fold]=len(ids);assert ids,(dataset,variant,fold,metric_key)
       for (v,seed),rs in rr.items():vals[v][seed].append(float(np.mean([rs[sid][metric_key] for sid in sorted(ids)])))
      a=[float(np.mean(vals['B0'][s])) for s in SEEDS];b=[float(np.mean(vals[variant][s])) for s in SEEDS];delta=np.array(b)-np.array(a)
      row['metrics'][metric_key]=dict(common_samples_by_fold=counts,baseline_by_seed=a,variant_by_seed=b,
       baseline_mean=float(np.mean(a)),variant_mean=float(np.mean(b)),delta_mean=float(delta.mean()),delta_std=float(delta.std()))
     rows.append(row)
 return rows

def aggregate():
 OUT.mkdir(parents=True,exist_ok=True)
 with (OUT/'report.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  results={};missing=[];failed=[]
  for cfg in configs():
   p=cfg.run/'result.json'
   if p.exists():results[(cfg.dataset,cfg.variant,cfg.fold,cfg.seed)]=load(p)
   else:
    missing.append(cfg.__dict__)
    if (cfg.run/'failure.json').exists():failed.append(dict(cfg.__dict__,failure=load(cfg.run/'failure.json')))
  table=[]
  for dataset in ['MVGT','GFIE']:
   folds=FOLDS if dataset=='MVGT' else ['official']
   for variant in VARIANTS:
    if variant=='M1' and dataset=='GFIE':continue
    need=[(dataset,variant,f,s) for s in SEEDS for f in folds]
    if not all(k in results for k in need):continue
    for method in METHODS:
     row=dict(dataset=dataset,variant=variant,name=VARIANTS[variant]['name'],decoder=method,selections={})
     for sel in ['best_3d','best_loss']:
      metrics={}
      for label,key in [('3d_cm','distance_3d'),('angle_deg','angle'),('initial_angle_deg','initial_angle')]:
       per_seed=[float(np.mean([results[(dataset,variant,f,s)]['selections'][sel]['methods'][method][key]['mean'] for f in folds])) for s in SEEDS]
       metrics[label]=dict(mean=float(np.mean(per_seed)),std=float(np.std(per_seed)),by_seed=per_seed)
      metrics['abstentions_by_seed']=[sum(results[(dataset,variant,f,s)]['selections'][sel]['abstentions'] for f in folds) for s in SEEDS]
      row['selections'][sel]=metrics
     table.append(row)
  result=dict(status='complete' if not missing else 'partial',updated_utc=now(),completed=len(results),total=len(configs()),failed=failed,missing=missing,table=table,
       notes=['Fixed lambda=10, seeds42/43; MVGT four-fold macro then seed mean/std; GFIE official split.',
        'MVGT input=headbox eye; angle evaluation=dataset triangulated reference eye. GFIE input/evaluation=annotation eye.',
        'Two validation checkpoint rules retained; three decoders applied to the same checkpoints; final angle is from decoded target point.'])
  paired=paired_comparisons(results)
  result['paired_common_sample_comparisons']='paired_common_samples.json'
  write(OUT/'paired_common_samples.json',dict(updated_utc=now(),rows=paired,rule='Within each fold, intersection of baseline and variant, both seeds; separate valid 3D/angle sets; macro-average folds then seeds. Negative delta is improvement.'))
  write(OUT/'summary.json',result)
  lines=['# C0400 消融实验','',f"状态：{result['status']}；已完成 {len(results)}/{len(configs())} 个结果（含5个复用基线）；失败记录 {len(failed)}。",
   '','λ=10，双seed；MVGT四折等权后跨seed汇总，GFIE官方划分。角度使用MVGT三角化参考眼点/GFIE标注眼点。',
   '','|数据集|组|解码|初始角度°|验证3D：cm|验证3D：最终角度°|验证loss：cm|验证loss：最终角度°|',
   '|---|---|---|---:|---:|---:|---:|---:|']
  def fmt(v):return f"{v['mean']:.3f} ± {v['std']:.3f}"
  for x in table:
   a,b=x['selections']['best_3d'],x['selections']['best_loss']
   lines.append(f"|{x['dataset']}|{x['variant']} {x['name']}|{x['decoder']}|{fmt(a['initial_angle_deg'])}|{fmt(a['3d_cm'])}|{fmt(a['angle_deg'])}|{fmt(b['3d_cm'])}|{fmt(b['angle_deg'])}|")
  lines+=['','未完成的双seed/四折组不提前报告宏平均。各run目录保留逐样本结果、弃权、初始方向、hard attention回退和checkpoint信息。paired_common_samples.json另给出基线与每个变体、双seed共同有效样本上的配对比较，负差值代表改善。']
  (OUT/'report.md').write_text('\n'.join(lines)+'\n')
  print('REPORT',len(results),len(configs()),len(failed),flush=True)

def allocations():
 p=OUT/'submission.json'
 if not p.exists():return
 jobs=load(p)['jobs'];ids=[str(j['jobid']) for j in jobs]
 sq=subprocess.run(['squeue','-r','-h','-u','hanyt22','-o','%i|%j|%T|%N|%R|%S'],text=True,capture_output=True,check=True).stdout
 (OUT/'squeue_latest.txt').write_text(sq)
 states={}
 for line in sq.splitlines():
  a=line.split('|')
  if len(a)==6:states[a[0]]=a
 records=[]
 for job in jobs:
  jid=str(job['jobid'])
  if jid in states:
   a=states[jid];state=a[2]
   rec=dict(job,state=state,node=a[3] if state=='RUNNING' else None,reason=a[4],gpu_idx=None,actual_start_server=None)
   if state=='RUNNING':
    raw=subprocess.run(['scontrol','show','job','-dd',jid],text=True,capture_output=True,check=True).stdout
    out=OUT/'allocations';out.mkdir(exist_ok=True);(out/(jid+'.txt')).write_text(raw)
    t=re.search(r'StartTime=(\S+)',raw);g=re.search(r'IDX:([^)]+)',raw)
    rec.update(actual_start_server=t.group(1) if t else None,gpu_idx=g.group(1) if g else None)
   records.append(rec)
  else:records.append(dict(job,state='not_in_squeue; consult sacct or result',node=None,gpu_idx=None,actual_start_server=None))
 write(OUT/'allocation_summary.json',dict(utc=now(),server_timezone='UTC+08:00',jobs=records))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--reuse',action='store_true');p.add_argument('--allocations',action='store_true');a=p.parse_args()
 if a.reuse:reuse()
 if a.allocations:allocations()
 aggregate()
