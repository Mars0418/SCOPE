"""Shared account lock and explicit whole-batch dependencies, at most 2 GPUs."""
import fcntl
import getpass
import json
import re
import shlex
import subprocess
from .common import ROOT,OUT,NODES,atomic

REGISTRY=ROOT/'outputs/two_gpu_scheduler_v1'

def active():
    jobs=[]
    ids=subprocess.check_output(['squeue','--array','-u',getpass.getuser(),'-h','-o','%i'],text=True).split()
    for jid in ids:
        raw=subprocess.check_output(['scontrol','show','job',jid,'-o'],text=True)
        d=dict(re.findall(r'(\w+)=(\S+)',raw))
        scope=d.get('ReqNodeList','(null)');assert scope!='(null)',(jid,scope)
        nodes=subprocess.check_output(['scontrol','show','hostnames',scope],text=True).split()
        assert nodes and set(nodes)<=set(NODES),(jid,nodes)
        m=re.search(r'(?:^|,)gres/gpu=(\d+)',d.get('AllocTRES',''))
        jobs.append(dict(id=jid,state=d['JobState'],nodes=nodes,gpus=int(m[1]) if m else 0,
                         dependency=d.get('Dependency'),tres=d.get('ReqTRES')))
    assert sum(j['gpus'] for j in jobs)<=2,jobs
    return jobs

def submit(key,module,args=(),deps=(),gpu=False,hours=12,mem='24G',lane=0,hold=False):
    REGISTRY.mkdir(exist_ok=True);OUT.mkdir(exist_ok=True)
    with (REGISTRY/'scheduler.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        before=active()
        path=OUT/'jobs.json';jobs=json.loads(path.read_text()) if path.exists() else {}
        if key in jobs: return jobs[key]['id']
        # Unregistered external GPU jobs must finish before any new GPU work.
        own={j['id'] for j in jobs.values()}
        external=[j['id'] for j in before if j['id'] not in own]
        dependencies=list(deps)
        if external and gpu:dependencies.append('afterany:'+':'.join(external))
        if gpu:
            assert lane in [0,1]
            previous=[j['id'] for j in jobs.values() if j['gpus'] and j.get('lane',0)==lane]
            if previous:dependencies.append('afterany:'+previous[-1])
        active_ids={j['id'] for j in before}
        normalized=[]
        for expression in dependencies:
            kind,*ids=expression.split(':');pending=[]
            for jid in ids:
                if jid in active_ids:pending.append(jid);continue
                states=subprocess.check_output(['sacct','-X','-n','-P','-j',jid,'--format=JobID,State'],text=True).strip().splitlines()
                found=[line.split('|')[1] for line in states if line.split('|')[0]==jid]
                assert found,(jid,'missing_accounting')
                if kind=='afterok':assert found[0]=='COMPLETED',(jid,found)
            if pending:normalized.append(kind+':'+':'.join(pending))
        dependencies=normalized
        logs=OUT/'logs';logs.mkdir(exist_ok=True)
        cmd=['sbatch','--parsable','--partition=gpu','--nodes=1','--ntasks=1',
             '--nodelist=gpu03','--cpus-per-task=4','--mem='+mem,f'--time={hours}:00:00',
             '--job-name=SP_'+key,'--chdir='+str(ROOT/'src'),'--output='+str(logs/(key+'_%j.log'))]
        if gpu:cmd.append('--gres=gpu:rtx_5090:1')
        if hold:cmd.append('--hold')
        if dependencies:cmd+=['--dependency='+','.join(dependencies),'--kill-on-invalid-dep=yes']
        command=['env','PYTHONPATH='+str(ROOT/'src'),'OMP_NUM_THREADS=2','MKL_NUM_THREADS=2',
                 'OPENBLAS_NUM_THREADS=2','XFORMERS_DISABLED=1','HF_HUB_OFFLINE=1',
                 'CUBLAS_WORKSPACE_CONFIG=:4096:8',str(ROOT/'envs/selfmvgte/bin/python'),
                 '-u','-m','experiments.selfmvgte_paper_v2.'+module]+list(args)
        jid=subprocess.check_output(cmd+['--wrap',shlex.join(command)],text=True).strip().split(';')[0]
        jobs[key]=dict(id=jid,node='gpu03',gpus=int(gpu),lane=lane if gpu else None,dependencies=dependencies,command=command,held_for_assets=hold)
        atomic(path,jobs)
        regpath=REGISTRY/'registry.json'
        registry=json.loads(regpath.read_text()) if regpath.exists() else dict(global_gpu_limit=2,allowed_nodes=NODES,batches={})
        registry['batches'][str(OUT)]={'tasks':jobs,'global_gpu_limit':2,'allowed_nodes':NODES}
        atomic(regpath,registry)
        print('SUBMITTED',key,jid,'GPU',int(gpu),'DEPENDENCIES',dependencies,flush=True)
        return jid
