"""Independent one-GPU jobs, bounded CPU preparation, gpu03/gpu07 only."""
import argparse,subprocess,shutil
from .common import *
def plan():
 tasks=[];nodes=[]
 def add(name,kind,config=None,depends=None,gpu=False,nice=0,**extra):
  i=len(tasks);t=dict(kind=kind,**extra)
  if config:t['config']=config.__dict__
  tasks.append(t);nodes.append(dict(index=i,name=name,kind=kind,config=config.__dict__ if config else None,depends=depends or [],gpu=gpu,nice=nice));return i
 checks=add('AB_checks','checks');reuse=add('AB_reuse5','reuse',depends=[checks])
 upstream=add('AB_MVD_GF_s43','upstream',depends=[checks],gpu=True);prep={}
 for ds in ['MVGT','GFIE']:
  for fold in (FOLDS if ds=='MVGT' else ['official']):
   for seed in SEEDS:
    cfg=Config(ds,fold,'D1',seed)
    prep[(ds,fold,'D1',seed)]=add(f'ABprep_D_{ds}_{fold}_s{seed}','prepare',cfg,depends=[upstream] if ds=='GFIE' and seed==43 else [checks])
 for v in ['S1','S2','N1','N2']:
  for ds in ['MVGT','GFIE']:
   if v.startswith('N') and ds=='MVGT':continue
   for fold in (FOLDS if ds=='MVGT' else ['official']):
    cfg=Config(ds,fold,v,42);i=add(f'ABprep_{v}_{ds}_{fold}','prepare',cfg,depends=[checks],nice=20)
    for s in SEEDS:prep[(ds,fold,v,s)]=i
 smoke=add('AB_DA3_smoke','geometry',depends=[checks],gpu=True,nice=50,smoke=True)
 geometry=[add(f'AB_DA3_part{i}','geometry',depends=[smoke],gpu=True,nice=50,shard=i) for i in range(4)]
 for fold in FOLDS:
  cfg=Config('MVGT',fold,'M1',42);i=add(f'ABprep_M1_{fold}','prepare',cfg,depends=geometry,nice=50)
  for s in SEEDS:prep[('MVGT',fold,'M1',s)]=i
 trains=[]
 for v in ['D1','B0','A0','A1','A2','A3','A4','N1','N2','S1','S2','M1']:
  for ds in ['MVGT','GFIE']:
   if v=='M1' and ds=='GFIE':continue
   for fold in (FOLDS if ds=='MVGT' else ['official']):
    for seed in SEEDS:
     cfg=Config(ds,fold,v,seed)
     if cfg.reuse:continue
     dep=checks if cfg.uses_original else prep[(ds,fold,v,seed)]
     alias=dict(Commons='Co',Kitchen='Ki',Lab='La',Shop='Sh',official='GF')[fold]
     trains.append(add(f'AB_{alias}_{v}_s{seed}','train',cfg,depends=[dep],gpu=True,nice=0 if v in ['D1','B0','A0','A1','A2','A3','A4'] else 50 if v=='M1' else 20))
 add('AB_final_report','report',depends=trains+[reuse],nice=60)
 assert len(trains)==113
 return tasks,nodes
def initialize():
 OUT.mkdir(parents=True,exist_ok=True);tasks,nodes=plan()
 if (OUT/'protocol.json').exists():
  assert load(OUT/'tasks.json')==tasks and load(OUT/'job_plan.json')==nodes;verify_sources();return
 paths=list(SRC.glob('*.py'))
 for rel in ['gaze_visibility_count_v1','gaze_interaction_v1','c0400_lossweight_v1','gfie_c0400_v1','mv_direction_fusion_v1','mvdir_gfie_geo_v1','gaze_mixed400_best3d_v1']:
  paths.extend((ROOT/'src/experiments'/rel).glob('*.py'))
 for name in ['factorial_inputs.py','factorial_train.py','direction_swap_experiment.py','reconstruction.py','surface_sampling.py','sampling.py','uniform_decode.py','model_w7_person_view.py','w6_supervision.py','training.py','w_series.py','direction_lookat.py','w3_candidate_study.py']:
  paths.append(ROOT/'src/cvgte'/name)
 paths.append(ROOT/'src/experiments/gaze_interaction_v1/angular_wse.so')
 for c in configs():
  if c.variant=='D1' and c.upstream.exists():paths.append(c.upstream)
 paths.extend([ROOT/'outputs/c0400_lossweight_v1/gfie_dataeye/prepared.json',
   ROOT/'outputs/c0400_lossweight_v1/gfie_dataeye/input_audit.jsonl',
   ROOT/'outputs/gfie_c0400_v1/manifest.json',
   ROOT/'outputs/mvdir_gfie_geo_v1/seed42/prepared.json'])
 sources={str(p.relative_to(ROOT)):sha(p) for p in sorted(set(paths))}
 for rel in sources:
  p=OUT/'source_snapshot'/rel;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/rel,p)
 protocol=dict(version=2,authorized_client_date='2026-10-27',created_utc=now(),lambda_dir=10,variants=VARIANTS,seeds=SEEDS,sources=sources,
  configs=[c.__dict__ for c in configs()],training_count=113,reused_baselines=5,
  datasets=dict(MVGT=dict(folds=FOLDS,input_eye='headbox estimated',angle_eye='triangulated reference E_ref'),GFIE=dict(folds=['official'],input_eye='annotation',angle_eye='annotation',geometry='Kinect depth')),
  training='Same C0400 initializer/loss/Adam1e-4/batch8/order; best3D and bestloss; AND patience10; max100 MVGT/60 GFIE',
  hard_attention='Only mask gaze-to-point attention; keep all candidates; nearest angular supported candidate fallback if empty, report fallbacks',
  direction='Frozen fold/seed-specific MVDir geometry; rebuild direction-dependent frame, metadata and WSE',
  sampling='Same real cloud, WSE seed42; one factor at a time, no coordinate noise or GT filtering',
  geometry='DA3 six-view448x336, official calibration; same crossview3% filter, historical voxel0.002 scale, max50k, official depth raster; recompute near/P95 with same eye; GFIE unchanged',
  evaluation='Two fixed selected CPs, three decoders; local radius0.02scale; all test IDs and abstentions; input angle diagnostic, final-point angle outcome',
  scheduling=dict(nodes=['gpu03','gpu07'],gpu_per_training=1,available_gpu_capacity=16,
   cpu_preparation='two arrays %4 plus GFIE43 plus DA3 array %4, each4CPU: at most52CPU globally',
   priority='direction/attention, then sampling/count, then DA3; true dependencies only'))
 write(OUT/'tasks.json',tasks);write(OUT/'job_plan.json',nodes);write(OUT/'protocol.json',protocol)
 shell='#!/bin/bash\nset -euo pipefail\nexport PYTHONPATH='+str(ROOT/'src')+'\nexport PYTHONDONTWRITEBYTECODE=1\nexport HF_HUB_OFFLINE=1\nexport OMP_NUM_THREADS=4\nexport MKL_NUM_THREADS=4\nexport OPENBLAS_NUM_THREADS=1\nexport CUBLAS_WORKSPACE_CONFIG=:4096:8\nexport PREP_WORKERS=4\ncd '+str(ROOT/'src')+'\n'+str(ROOT/'envs/selfmvgte/bin/python')+' -u -m experiments.c0400_ablation_v1.task "INDEX_EXPR"\n'
 shell=shell.replace('INDEX_EXPR',chr(36)+'{SLURM_ARRAY_TASK_ID:-'+chr(36)+'1}')
 p=OUT/'run.sh';p.write_text(shell);p.chmod(0o755)
 (OUT/'README.md').write_text('# C0400消融执行入口\n\nλ=10；seed42/43；MVGT四折、GFIE官方划分；118结果，复用5个基线，新训练113次。\n\nB0基线；D1 MVDir；A0无角度先验；A1/A2硬注意力15/30°；A3/A4软注意力σ10/30°；S1/S2采样σ10/30°；N1/N2 200/800点；M1 DA3。\n\n只用gpu03/gpu07，独立单卡训练、CPU准备限制并发。submission.json登记JobID和依赖；allocation_summary.json及job_events记录实际分配；runs保留逐样本结果；report.md展示完整双seed组。\n')
 print('INITIALIZED',len(tasks),flush=True)
def audit_account():
 def cap(cmd):return subprocess.run(cmd,text=True,capture_output=True,check=True).stdout
 account=cap(['squeue','-u','hanyt22','-o','%i|%j|%T|%N|%R|%S'])
 nodes=cap(['scontrol','show','node','gpu03,gpu07']);gres=cap(['sinfo','-N','-p','gpu','-O','NodeList:10,StateLong:12,Gres:35,GresUsed:55'])
 write(OUT/('account_before_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S')+'.json'),dict(utc=now(),account=account,nodes=nodes,gres=gres))
 allnodes=set(cap(['sinfo','-N','-h','-o','%N']).split());assert {'gpu03','gpu07'}<=allnodes
 return ','.join(sorted(allnodes-{'gpu03','gpu07'})),account,gres
def submit(only_checks=False):
 initialize();exclude,account,gres=audit_account();print(account,gres,flush=True)
 nodes=load(OUT/'job_plan.json');rec=load(OUT/'submission.json') if (OUT/'submission.json').exists() else dict(jobs=[],created_utc=now())
 done={j['task_index']:j for j in rec['jobs']}
 if not only_checks:
  check=load(OUT/'checks_cpu.json');assert check['status']=='passed' and check['protocol_sha256']==sha(OUT/'protocol.json')
 def one(group,array=False):
  if not group:return
  fresh=[n for n in group if n['index'] not in done]
  if not fresh:return
  assert len(fresh)==len(group)
  n=group[0];assert all(x['depends']==n['depends'] for x in group)
  depids=[done[i]['jobid'] for i in n['depends']];kind=n['kind'];gpu=n['gpu']
  name=n['name'] if not array else ('ABprep_D' if n['config']['variant']=='D1' else 'ABprep_SN' if n['nice']==20 else 'ABprep_M1')
  cmd=['sbatch','--parsable','--partition=gpu','--nodes=1','--ntasks=1','--exclude='+exclude,
    '--cpus-per-task='+('2' if kind in ['reuse','report'] else '4'),
    '--mem='+('32G' if kind=='train' else '16G' if kind in ['checks','prepare','geometry'] else '8G'),
    '--time='+('12:00:00' if kind=='train' else '08:00:00' if kind in ['prepare','geometry'] else '01:00:00'),
    '--nice='+str(n['nice']),'--job-name='+name,'--chdir='+str(ROOT/'src'),'--output='+str(OUT/'logs'/(name+'_%A_%a.log'))]
  if gpu:cmd+=['--gres=gpu:rtx_5090:1']
  if depids:cmd+=['--dependency='+('afterany:' if kind=='report' else 'afterok:')+':'.join(depids),'--kill-on-invalid-dep=yes']
  if array:cmd+=['--array='+','.join(str(x['index']) for x in group)+'%4']
  cmd += [str(OUT/'run.sh'),str(n['index'])];(OUT/'logs').mkdir(exist_ok=True)
  p=subprocess.run(cmd,text=True,capture_output=True,check=True);jid=p.stdout.strip().split(';')[0];assert jid.isdigit()
  for x in group:
   entry=dict(task_index=x['index'],jobid=jid+'_'+str(x['index']) if array else jid,name=x['name'],kind=x['kind'],config=x['config'],
    requested_nodes=['gpu03','gpu07'],dependencies=[done[d]['jobid'] for d in x['depends']],submitted_utc=now(),command=cmd)
   rec['jobs'].append(entry);done[x['index']]=entry
  write(OUT/'submission.json',rec);print('SUBMITTED',jid,name,'tasks',[x['index'] for x in group],flush=True)
 one([nodes[0]])
 if only_checks:return
 one([nodes[1]]);one([nodes[2]])
 prep=[x for x in nodes if x['kind']=='prepare']
 one([x for x in prep if x['config']['variant']=='D1' and x['depends']==[0]],True)
 one([x for x in prep if x['nice']==20],True)
 for x in prep:
  if x['config']['variant']=='D1' and x['depends']!=[0]:one([x])
 for x in nodes:
  if x['kind']=='train' and x['config']['variant']!='M1':one([x])
 for x in nodes:
  if x['kind']=='geometry':one([x])
 one([x for x in prep if x['config']['variant']=='M1'],True)
 for x in nodes:
  if x['kind']=='train' and x['config']['variant']=='M1':one([x])
 one([x for x in nodes if x['kind']=='report'])
 print('SUBMISSION_COMPLETE',len(rec['jobs']),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--only-checks',action='store_true');p.add_argument('--init-only',action='store_true');a=p.parse_args()
 initialize() if a.init_only else submit(a.only_checks)
