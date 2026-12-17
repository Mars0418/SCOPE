"""Submit only real data/checkpoint dependencies on gpu03 and gpu07."""
import argparse,collections,os,re,shlex,subprocess
from .base import *
from .protocol import freeze_training,verify_training

def account_audit():
    env=dict(os.environ,TZ='America/New_York')
    queue=subprocess.check_output(['squeue','-u',os.environ.get('USER','hanyt22'),'-o','%i|%j|%T|%N|%R|%b'],text=True,env=env)
    nodes={n:subprocess.check_output(['scontrol','show','node',n],text=True) for n in ['gpu07','gpu03']}
    return dict(checked_utc=now(),queue=queue,nodes=nodes)

def submit(name,module,args,node,gpu=False,dependencies=None,array=None,mem='24G',limit='12:00:00'):
    assert node in ['gpu03','gpu07']
    env=['env','PYTHONPATH='+str(ROOT/'src'),'OMP_NUM_THREADS=2','MKL_NUM_THREADS=2','OPENBLAS_NUM_THREADS=2',
         'HF_HUB_OFFLINE=1','XFORMERS_DISABLED=1','CUBLAS_WORKSPACE_CONFIG=:4096:8',str(ROOT/'envs/selfmvgte/bin/python'),'-u','-m',module]
    command=shlex.join(env+args)
    if array:command+=' --shard "$SLURM_ARRAY_TASK_ID"'
    flags=['sbatch','--parsable','--partition=gpu','--nodes=1','--ntasks=1','--nodelist='+node,'--cpus-per-task=4',
        '--mem='+mem,'--time='+limit,'--job-name='+name,'--chdir='+str(ROOT/'src'),
        '--output='+str(OUT/'logs'/(name+'_%A_%a.log')),'--kill-on-invalid-dep=yes']
    if gpu:flags+=['--gres=gpu:rtx_5090:1']
    if dependencies:flags+=['--dependency='+dependencies]
    if array:flags+=['--array='+array]
    flags+=['--wrap',command]
    job=subprocess.check_output(flags,text=True).strip().split(';')[0]
    return dict(id=job,name=name,requested_node=node,gpu_requested=int(gpu),dependencies=dependencies,
                array=array,submitted_utc=now(),command=command)

def snapshot(jobs):
    env=dict(os.environ,TZ='America/New_York');result=[]
    for key,job in jobs.items():
        txt=subprocess.check_output(['scontrol','show','job',job['id'],'-d'],text=True,env=env)
        def field(name):
            m=re.search(r'\b'+name+r'=([^\s]+)',txt);return m[1] if m else None
        gpu=re.search(r'IDX:([^)]*)',txt)
        result.append(dict(key=key,job_id=job['id'],name=job['name'],state=field('JobState'),reason=field('Reason'),
            requested_node=field('ReqNodeList'),actual_node=field('NodeList'),physical_gpu_idx=gpu[1] if gpu else None,
            actual_start_new_york=field('StartTime'),timezone='America/New_York'))
    return result

def launch(grouping='room',noise='N025'):
    if (OUT/'launch_complete.json').exists():return read(OUT/'training_jobs.json')
    assert read(OUT/'pilot/training_check.json')['status']=='passed'
    p=freeze_training(grouping,noise)
    from .inputs import make_splits
    make_splits()
    account=account_audit();save(OUT/'submission_account_audit.json',account);print(account['queue'],flush=True)
    raw=read(OUT/'raw_jobs.json');path=OUT/'training_jobs.json';jobs=read(path) if path.exists() else {}
    def add(key,*args,**kwargs):
        if key in jobs:return jobs[key]['id']
        jobs[key]=submit(*args,**kwargs);save(path,jobs);print('SUBMITTED',key,jobs[key]['id'],flush=True);return jobs[key]['id']
    prefix='experiments.egobody_gaze400_v1.'
    r0=add('r0','EG400_train_r0',prefix+'inputs',['calibrate'],'gpu07',dependencies='afterok:'+raw['finalize'],mem='8G')
    c07=add('candidates07','EG400_candidates07',prefix+'inputs',['candidates'],'gpu07',dependencies='afterok:'+r0,array='0-31',mem='8G',limit='1-00:00:00')
    c03=add('candidates03','EG400_candidates03',prefix+'inputs',['candidates'],'gpu03',dependencies='afterok:'+r0,array='32-63',mem='8G',limit='1-00:00:00')
    ready=add('ready','EG400_inputs_merge',prefix+'inputs',['finalize'],'gpu07',dependencies='afterok:'+c07+':'+c03,mem='8G')
    pre=add('preflight','EG400_GPU_check',prefix+'checks',['formal'],'gpu07',gpu=True,dependencies='afterok:'+ready,mem='24G',limit='01:00:00')
    training=[]
    # Two nodes are already fully occupied by authorized work. Pin balanced independent
    # runs to them; no chain or batch barrier between folds/seeds. Slurm supplies the GPUs.
    for i,fold in enumerate(p['policy']['folds']):
        for seed in SEEDS:
            node='gpu07' if i%2==0 else 'gpu03'
            key=f'{fold}_s{seed}';name=f'EG400_{i:02}_s{seed}'
            job=add(key,name,prefix+'run',['task','--fold',fold,'--seed',str(seed)],node,gpu=True,
                dependencies='afterok:'+pre,mem='24G',limit='2-20:00:00')
            training.append(job)
    add('report','EG400_report',prefix+'run',['aggregate'],'gpu07',dependencies='afterany:'+':'.join(training),mem='8G')
    save(OUT/'submission_status.json',dict(timezone='America/New_York',checked_utc=now(),jobs=snapshot(jobs)))
    save(OUT/'launch_complete.json',dict(status='submitted',training_runs=len(training),policy=p['policy'],jobs_sha256=digest(path),submitted_utc=now()))
    return jobs

def main():
    p=argparse.ArgumentParser();p.add_argument('--grouping',choices=['room','scene'],default='room');p.add_argument('--noise',choices=['N025','none'],default='N025')
    a=p.parse_args();print(json.dumps(launch(a.grouping,a.noise)),flush=True)
if __name__=='__main__':main()
