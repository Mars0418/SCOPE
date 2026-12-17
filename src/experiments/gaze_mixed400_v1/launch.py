"""CPU input preparation now; globally serialized GPU batch, two seeds only."""
import fcntl
import getpass
import json
import re
import shlex
import subprocess
from . import inputs as inp

REGISTRY=inp.ROOT/'outputs/two_gpu_scheduler_v1'
MODULE='experiments.gaze_mixed400_v1.run'

def active_jobs():
    ids=subprocess.check_output(['squeue','--array','-u',getpass.getuser(),'-h','-o','%i'],text=True).split()
    result=[]
    for jid in ids:
        raw=subprocess.check_output(['scontrol','show','job',jid,'-o'],text=True)
        d=dict(re.findall(r'(\w+)=(\S+)',raw));scope=d.get('ReqNodeList','(null)')
        assert scope!='(null)',(jid,'missing node scope')
        nodes=subprocess.check_output(['scontrol','show','hostnames',scope],text=True).split()
        assert nodes and set(nodes)<=set(inp.NODES),(jid,nodes)
        m=re.search(r'(?:^|,)gres/gpu=(\d+)',d.get('AllocTRES',''))
        result.append(dict(id=jid,state=d['JobState'],nodes=nodes,gpus=int(m[1]) if m else 0,
            dependency=d.get('Dependency'),tres=d.get('ReqTRES')))
    assert sum(j['gpus'] for j in result)<=2,result
    return result

def submit(name,args,node,deps=(),gpu=False,array=None,hours=12):
    assert node in inp.NODES
    logs=inp.OUT/'logs';logs.mkdir(exist_ok=True)
    cmd=['sbatch','--parsable','--partition=gpu','--nodes=1','--ntasks=1','--nodelist='+node,
        '--cpus-per-task='+('4' if gpu else '2'),'--mem='+('32G' if gpu else '12G'),
        f'--time={hours}:00:00','--job-name=M400_'+name,'--chdir='+str(inp.ROOT/'src'),
        '--output='+str(logs/(name+'_%A_%a.log'))]
    if gpu:cmd+=['--gres=gpu:rtx_5090:1']
    if array:cmd+=['--array='+array]
    if deps:cmd+=['--dependency='+','.join(deps),'--kill-on-invalid-dep=yes']
    command=['env','PYTHONPATH='+str(inp.ROOT/'src'),'OMP_NUM_THREADS=2','MKL_NUM_THREADS=2',
        'OPENBLAS_NUM_THREADS=2','HF_HUB_OFFLINE=1','XFORMERS_DISABLED=1','CUBLAS_WORKSPACE_CONFIG=:4096:8',
        str(inp.ROOT/'envs/selfmvgte/bin/python'),'-u','-m',MODULE]+list(args)
    wrap=shlex.join(command)
    if array:wrap+=' --shard "$SLURM_ARRAY_TASK_ID"'
    jid=subprocess.check_output(cmd+['--wrap',wrap],text=True).strip().split(';')[0]
    assert jid.isdigit();print('SUBMITTED',name,jid,node,'GPU',int(gpu),flush=True)
    return dict(id=jid,node=node,gpus=int(gpu),dependencies=list(deps),array=array)

def main():
    REGISTRY.mkdir(exist_ok=True)
    with (REGISTRY/'scheduler.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        before=active_jobs();inp.freeze()
        path=inp.OUT/'jobs.json';jobs=json.loads(path.read_text()) if path.exists() else dict(
            global_gpu_limit=2,allowed_nodes=inp.NODES,formal_training_runs=2,
            account_before=before,tasks={})
        rp=REGISTRY/'registry.json'
        registry=json.loads(rp.read_text()) if rp.exists() else dict(global_gpu_limit=2,allowed_nodes=inp.NODES,batches={})
        assert registry['global_gpu_limit']==2 and set(registry['allowed_nodes'])==set(inp.NODES)
        def save():
            inp.atomic_json(path,jobs);registry['batches'][str(inp.OUT)]=jobs;inp.atomic_json(rp,registry)
        if 'smoke' not in jobs:
            jobs['smoke']=submit('cpu_smoke',['smoke'],'gpu01',hours=2);save()
        for key,node,array in [('prepare01','gpu01','0-7%4'),('prepare03','gpu03','8-15%4')]:
            if key not in jobs:
                jobs[key]=submit(key,['prepare'],node,['afterok:'+jobs['smoke']['id']],array=array);save()
        if 'finalize' not in jobs:
            jobs['finalize']=submit('ready',['finalize'],'gpu01',
                ['afterok:'+jobs['prepare01']['id']+':'+jobs['prepare03']['id']],hours=1);save()
        if 'preflight' not in jobs:
            own={v['id'] for v in jobs.values() if isinstance(v,dict) and 'id' in v}
            own.update(v['id'] for v in jobs['tasks'].values())
            external=[r['id'] for r in before if r['id'] not in own]
            deps=['afterok:'+jobs['finalize']['id']]
            if external:deps.append('afterany:'+':'.join(external))
            jobs['external_batch_barrier']=external
            jobs['preflight']=submit('gpu_check',['preflight'],'gpu03',deps,gpu=True,hours=2);save()
        for seed,node in zip(inp.SEEDS,inp.NODES):
            key='seed'+str(seed)
            if key not in jobs['tasks']:
                jobs['tasks'][key]=dict(submit(key,['task','--seed',str(seed)],node,
                    ['afterok:'+jobs['preflight']['id']],gpu=True),seed=seed);save()
        if 'report' not in jobs:
            jobs['report']=submit('report',['aggregate'],'gpu01',
                ['afterok:'+':'.join(v['id'] for v in jobs['tasks'].values())],hours=1);save()
        jobs['account_after']=active_jobs();jobs['status']='submitted';save()
        print('MIX400_SUBMITTED',json.dumps({k:v for k,v in jobs.items() if not k.startswith('account_')}),flush=True)

if __name__=='__main__':main()
