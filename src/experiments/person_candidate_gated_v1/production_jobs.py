"""Audited two-node Slurm DAG. Only this experiment's exact recorded jobs may be released."""
from pathlib import Path
import json,subprocess,datetime,fcntl,os,sys,hashlib
ROOT=Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project');OUT=ROOT/'outputs/person_candidate_gated_v1/full_v1'
FOLDS=['Commons','Kitchen','Lab','Shop'];GROUPS=[('MVGT',f) for f in FOLDS]+[('GFIE','official'),('EgoBody','wearer10')]
def write(path,obj):
 p=Path(path);t=p.with_suffix('.tmp');t.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n');t.replace(p)
def command(args):return subprocess.check_output(args,text=True).strip()
def audit():
 raw=command(['squeue','-u','hanyt22','-h','-o','%i|%j|%T|%N|%R']);records=[];nodes=set()
 for line in raw.splitlines():
  jid,name,state,nodelist,reason=line.split('|',4);detail=command(['scontrol','show','job','-d',jid.split('_[',1)[0]]);records.append(dict(job_id=jid,name=name,state=state,detail=detail))
  if nodelist and nodelist not in ['(null)','None']:
   nodes.update(command(['scontrol','show','hostnames',nodelist]).splitlines())
  if state=='PENDING' and name not in ['PCG_preflight'] and not name.startswith('PCG_'):
   if 'ExcNodeList=gpu[01-08]' not in detail and not ('ReqNodeList=gpu09' in detail or 'ReqNodeList=gpu10' in detail):
    raise RuntimeError('Other account pending task needs two-node allocation audit: '+jid)
 if not nodes <= {'gpu09','gpu10'}:raise RuntimeError('Account occupies other nodes: '+repr(nodes))
 record=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),allowed_nodes=['gpu09','gpu10'],actual_nodes=sorted(nodes),jobs=records)
 write(OUT/'account_audit_latest.json',record);return record
class Scheduler:
 def __init__(self):
  self.lock=(OUT/'submission.lock').open('w');fcntl.flock(self.lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  self.path=OUT/'jobs.json';self.jobs=json.loads(self.path.read_text()) if self.path.exists() else {}
 def submit(self,key,name,module,args=(),deps=(),gpu=False,mem='4G',cpus=2,array=None,hold=False,hours=72):
  if key in self.jobs:return self.jobs[key]['job_id']
  audit()
  cmd=['sbatch','--parsable','-p','gpu','--nodes=1','--ntasks=1','--exclude=gpu[01-08]',f'--cpus-per-task={cpus}',f'--mem={mem}',f'--time={hours}:00:00','--signal=B:USR1@120','--kill-on-invalid-dep=yes','--job-name='+name,'--output='+str(OUT/'logs'/f'{name}_%A_%a.log')]
  if gpu:cmd+=['--gres=gpu:rtx_5090:1']
  if deps:cmd+=['--dependency=afterok:'+':'.join(map(str,deps))]
  if array:cmd+=['--array='+array]
  if hold:cmd+=['--hold']
  cmd+=[str(OUT/'run_frozen.sh'),module,*map(str,args)]
  jid=command(cmd).split(';')[0]
  self.jobs[key]=dict(job_id=jid,name=name,module=module,args=list(args),dependencies=list(deps),gpu_per_task=int(gpu),cpus=cpus,memory=mem,array=array,held_for_stage1_report=hold,allowed_nodes=['gpu09','gpu10'],submitted_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),command=cmd)
  write(self.path,self.jobs);print(json.dumps(dict(key=key,job_id=jid,name=name,array=array,held=hold)),flush=True);return jid
 def initial(self):
  check=self.submit('preflight','PCG_preflight','experiments.person_candidate_gated_v1.production_preflight',gpu=True,hours=1)
  final={}
  for ds,fold,shards,gpu in [('MVGT','shared',2,False),('GFIE','official',8,False),('EgoBody','wearer10',16,True)]:
   args=['--dataset',ds,'--fold',fold,'--shards',str(shards),'--device','cuda' if gpu else 'cpu']
   prep=self.submit('person/'+ds,'PCG_P_'+ds,'experiments.person_candidate_gated_v1.production_prepare',['person',*args],deps=[check],array=f'0-{shards-1}',gpu=gpu,mem='4G' if gpu else '2G')
   final[ds]=self.submit('person_finalize/'+ds,'PCG_PF_'+ds,'experiments.person_candidate_gated_v1.production_prepare',['person_finalize',*args],deps=[prep],mem='1G',cpus=1,hours=1)
  initials=[]
  for ds,fold in GROUPS:
   for seed in [42,43]:
    key=f'initial/{ds}/{fold}/{seed}';args=['--dataset',ds,'--fold',fold,'--seed',str(seed),'--stage','initial','--epochs','30','--patience','5','--batch-size','64','--lr','0.0003']
    initials.append(self.submit(key,f'PCG_I_{ds}_{fold}_{seed}','experiments.person_candidate_gated_v1.production_train',args,deps=[final[ds]],gpu=True))
  self.submit('report/initial','PCG_report_initial','experiments.person_candidate_gated_v1.production_report',['initial'],deps=initials,hours=1)
 def downstream(self):
  if 'report/initial' not in self.jobs:raise RuntimeError('Submit initial DAG first')
  refinements=[]
  for ds,fold in GROUPS:
   args=['--dataset',ds,'--fold',fold,'--device','cpu'];shards={'MVGT':4,'GFIE':16,'EgoBody':32}[ds]
   setup=self.submit(f'setup/{ds}/{fold}',f'PCG_S_{ds}_{fold}','experiments.person_candidate_gated_v1.production_prepare',['candidate_setup',*args],deps=[self.jobs['report/initial']['job_id']],hold=True,hours=2)
   prep=self.submit(f'candidates/{ds}/{fold}',f'PCG_C_{ds}_{fold}','experiments.person_candidate_gated_v1.production_prepare',['candidates',*args,'--shards',str(shards)],deps=[setup],array=f'0-{shards-1}')
   done=self.submit(f'candidate_finalize/{ds}/{fold}',f'PCG_CF_{ds}_{fold}','experiments.person_candidate_gated_v1.production_prepare',['candidate_finalize',*args,'--shards',str(shards)],deps=[prep],mem='1G',cpus=1,hours=1)
   for seed in [42,43]:
    ta=['--dataset',ds,'--fold',fold,'--seed',str(seed),'--stage','refine','--epochs','60','--patience','10','--batch-size','4','--lr','0.0001']
    refinements.append(self.submit(f'refine/{ds}/{fold}/{seed}',f'PCG_R_{ds}_{fold}_{seed}','experiments.person_candidate_gated_v1.production_train',ta,deps=[done],gpu=True))
  self.submit('report/refine','PCG_report_refine','experiments.person_candidate_gated_v1.production_report',['refine'],deps=refinements,hours=1)
 def release(self):
  audit();notice=OUT/'stage1_report_delivered.json'
  if not notice.exists():raise RuntimeError('Report first-stage angles and curves to user before release; record evidence in stage1_report_delivered.json')
  summary=OUT/'reports/initial_summary.json';payload=json.loads(summary.read_text());assert payload['status']=='complete' and len(payload['runs'])==12
  record=json.loads(notice.read_text());assert record['summary_sha256']==hashlib.sha256(summary.read_bytes()).hexdigest()
  for key,j in self.jobs.items():
   if key.startswith('setup/') and j['held_for_stage1_report']:
    detail=command(['scontrol','show','job',j['job_id']])
    if 'JobState=PENDING' not in detail:raise RuntimeError('Unexpected setup state '+detail)
    command(['scontrol','release',j['job_id']]);j['held_for_stage1_report']=False;j['released_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();write(self.path,self.jobs);print('RELEASED',j['job_id'])
 def status(self):
  audit();print(command(['squeue','-u','hanyt22','-o','%.22i %.34j %.12T %.12N %.20S %.28R']))
if __name__=='__main__':
 x=Scheduler();{'initial':x.initial,'downstream':x.downstream,'release':x.release,'status':x.status}[sys.argv[1]]()
