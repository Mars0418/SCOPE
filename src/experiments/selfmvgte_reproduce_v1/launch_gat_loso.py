"""Submit the main-method four-fold/two-seed run after teacher binding."""
import fcntl
import json
import re
import shlex
import shutil
import subprocess

from .launch_diagnostics import ROOT,REGISTRY,account,atomic
from .gat_loso_protocol import OUT
from .gat_loso_inputs import verify


def main():
    # Persistent evidence replaces expired preparation JobIDs. This also fails
    # before submission if the source-selected teacher is not yet complete.
    verify(deep=True)
    (OUT/'logs').mkdir(parents=True,exist_ok=True)
    with (REGISTRY/'scheduler.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        before=account();atomic(OUT/'account_before.json',before)
        assert all(j['request'] and set(j['request'])<={'gpu03','gpu07'} for j in before['jobs'] if j['state']=='PENDING')
        capacity={};used={}
        for node,raw in before['nodes'].items():
            tres=re.search(r'AllocTRES=([^\n]*)',raw).group(1)
            m=re.search(r'(?:^|,)gres/gpu=(\d+)',tres);used[node]=int(m.group(1)) if m else 0
            cpu=int(re.search(r'CPUAlloc=(\d+)',raw).group(1));mem=int(re.search(r'AllocMem=(\d+)',raw).group(1))
            totalmem=int(re.search(r'RealMemory=(\d+)',raw).group(1))
            capacity[node]=min(8-used[node],(128-cpu)//4,(totalmem-mem)//32768)
        jobs_path=OUT/'jobs.json';jobs=json.loads(jobs_path.read_text()) if jobs_path.exists() else {}

        def submit(key,args,node,gpu=True,deps=(),hours=12,mem='32G'):
            if key in jobs:return jobs[key]['id']
            command=['env','PYTHONPATH='+str(ROOT/'src'),'OMP_NUM_THREADS=2','MKL_NUM_THREADS=2','OPENBLAS_NUM_THREADS=2',
                'NUMPY_MADVISE_HUGEPAGE=0',
                str(ROOT/'envs/selfmvgte/bin/python'),'-u','-m','experiments.selfmvgte_reproduce_v1.gat_loso_run']+args
            wrapped=[str(ROOT/'envs/selfmvgte/bin/python'),'-u','-m','experiments.selfmvgte_reproduce_v1.run_allocated',
                '--record',str(OUT/'allocations'/(key+'_%j.json')),'--']+command
            cmd=['sbatch','--parsable','--partition=gpu','--nodes=1','--ntasks=1','--nodelist='+node,'--cpus-per-task=4',
                '--mem='+mem,f'--time={hours}:00:00','--job-name=SR1_'+key,'--chdir='+str(ROOT/'src'),
                '--output='+str(OUT/'logs'/(key+'_%j.log'))]
            if gpu:cmd+=['--gres=gpu:rtx_5090:1']
            if deps:cmd+=['--dependency=afterok:'+':'.join(deps),'--kill-on-invalid-dep=yes']
            jid=subprocess.check_output(cmd+['--wrap',shlex.join(wrapped)],text=True).strip().split(';')[0]
            jobs[key]=dict(id=jid,node=node,gpus=int(gpu),dependencies=list(deps),command=command,allocation_wrapper=wrapped)
            atomic(jobs_path,jobs);print('MAIN_LOSO_SUBMITTED',key,jid,node,list(deps),flush=True)
            return jid

        def choose_node():
            fit=[n for n in capacity if capacity[n]>0]
            return max(fit,key=lambda n:used[n]) if fit else min(used,key=used.get)

        checked=submit('check',['preflight'],choose_node(),hours=1,mem='16G')
        training=[]
        for fold in ['Commons','Kitchen','Lab','Shop']:
            for seed in [42,43]:
                node=choose_node()
                if capacity[node]>0:capacity[node]-=1
                used[node]+=1
                training.append(submit(f'{fold}_s{seed}',['task','--fold',fold,'--seed',str(seed)],node,deps=[checked]))
        submit('report',['report'],choose_node(),gpu=False,deps=training,hours=1,mem='8G')
        path=REGISTRY/'registry.json';registry=json.loads(path.read_text())
        if not (OUT/'registry_before.json').exists():shutil.copy2(path,OUT/'registry_before.json')
        registry.setdefault('batches',{})[str(OUT)]=dict(tasks=jobs,allowed_nodes=['gpu03','gpu07'],global_gpu_limit=16,
            policy='Validated persistent inputs; preflight->eight independent single-card fold/seed tasks->report')
        atomic(path,registry);atomic(OUT/'account_after.json',account())


if __name__=='__main__':main()
