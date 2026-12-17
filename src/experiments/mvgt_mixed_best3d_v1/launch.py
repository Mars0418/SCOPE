"""Account-wide audit plus two serial GPU lanes, including preflight and test."""
import fcntl
import getpass
import json
import re
import shlex
import subprocess
from . import inputs as inp

REGISTRY = inp.ROOT/'outputs/two_gpu_scheduler_v1'
MODULE = 'experiments.mvgt_mixed_best3d_v1.run'


def active_jobs():
    ids=subprocess.check_output(['squeue','--array','-u',getpass.getuser(),'-h','-o','%i'],text=True).split()
    result=[]
    for jid in ids:
        raw=subprocess.check_output(['scontrol','show','job',jid,'-o'],text=True)
        fields=dict(re.findall(r'(\w+)=(\S+)',raw))
        required=fields.get('ReqNodeList','(null)')
        assert required!='(null)', f'Job {jid} lacks explicit allowed-node scope'
        nodes=subprocess.check_output(['scontrol','show','hostnames',required],text=True).split()
        assert nodes and set(nodes)<=set(inp.NODES), f'Job {jid} has different node scope: {nodes}'
        allocated=fields.get('AllocTRES','')
        gpu=re.search(r'(?:^|,)gres/gpu=(\d+)',allocated)
        result.append(dict(job_id=jid,state=fields.get('JobState'),nodes=nodes,
            allocated_gpus=int(gpu.group(1)) if gpu else 0,dependency=fields.get('Dependency'),
            requested_tres=fields.get('ReqTRES'),requested_per_node=fields.get('TresPerNode',fields.get('TRESPerNode'))))
    assert sum(j['allocated_gpus'] for j in result)<=2, 'Account already exceeds the two-GPU limit'
    return result


def lane_nodes():
    free={}
    for node in inp.NODES:
        raw=subprocess.check_output(['scontrol','show','node',node,'-o'],text=True)
        fields=dict(re.findall(r'(\w+)=(\S+)',raw))
        def count(key):
            m=re.search(r'(?:^|,)gres/gpu=(\d+)',fields.get(key,''))
            return int(m.group(1)) if m else 0
        free[node]=count('CfgTRES')-count('AllocTRES')
    selected=[]
    for _ in range(2):
        node=max(inp.NODES,key=lambda n:free[n]);selected.append(node);free[node]-=1
    return selected


def submit(name,args,node,dependencies=(),gpu=False,hours=6):
    assert node in inp.NODES
    logs=inp.OUT/'logs';logs.mkdir(exist_ok=True)
    cmd=['sbatch','--parsable','--partition=gpu','--nodes=1','--ntasks=1',
        '--nodelist='+node,'--cpus-per-task='+('4' if gpu else '2'),
        '--mem='+('32G' if gpu else '12G'),f'--time={hours}:00:00',
        '--job-name='+name,'--chdir='+str(inp.ROOT/'src'),'--output='+str(logs/(name+'_%j.log'))]
    if gpu:cmd+=['--gres=gpu:rtx_5090:1']
    if dependencies:cmd+=['--dependency='+','.join(dependencies),'--kill-on-invalid-dep=yes']
    command=['env','PYTHONPATH='+str(inp.ROOT/'src'),'CUBLAS_WORKSPACE_CONFIG=:4096:8',
        'OMP_NUM_THREADS=2','OPENBLAS_NUM_THREADS=2','MKL_NUM_THREADS=2',
        'HF_HUB_OFFLINE=1','XFORMERS_DISABLED=1',str(inp.ROOT/'envs/selfmvgte/bin/python'),'-u','-m',MODULE]+args
    jid=subprocess.check_output(cmd+['--wrap',shlex.join(command)],text=True).strip().split(';')[0]
    assert jid.isdigit()
    print('SUBMITTED',jid,name,node,'GPU' if gpu else 'CPU',flush=True)
    return dict(job_id=jid,name=name,node=node,gpus=1 if gpu else 0,dependencies=list(dependencies))


def main():
    REGISTRY.mkdir(exist_ok=True)
    with (REGISTRY/'scheduler.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        before=active_jobs()
        inp.freeze()
        path=inp.OUT/'jobs.json'
        jobs=json.loads(path.read_text()) if path.exists() else dict(
            allowed_nodes=inp.NODES,global_gpu_limit=2,formal_training_runs=24,
            lane_nodes=lane_nodes(),account_jobs_before_submission=before,tasks={})
        registry_path=REGISTRY/'registry.json'
        registry=json.loads(registry_path.read_text()) if registry_path.exists() else dict(global_gpu_limit=2,allowed_nodes=inp.NODES,batches={})
        def persist():
            inp.atomic_json(path,jobs)
            registry['batches'][str(inp.OUT)]=jobs
            inp.atomic_json(registry_path,registry)
        if 'preflight' not in jobs:
            # Finish the whole existing account batch before this batch can use GPUs.
            blockers=[j['job_id'] for j in before]
            dependencies=['afterany:'+':'.join(blockers)] if blockers else []
            jobs['preflight']=submit('MB3_check',['preflight'],jobs['lane_nodes'][0],dependencies,gpu=True,hours=1)
            persist()
        previous=[None,None]
        for i,(variant,seed) in enumerate((v,s) for v in inp.VARIANTS for s in inp.SEEDS):
            lane=i%2;key=f'{variant}_s{seed}'
            if key not in jobs['tasks']:
                deps=['afterok:'+jobs['preflight']['job_id']]
                if previous[lane]:deps+=['afterany:'+previous[lane]]
                jobs['tasks'][key]=dict(submit('MB3_'+key,['task','--variant',variant,'--seed',str(seed)],
                    jobs['lane_nodes'][lane],deps,gpu=True,hours=12),variant=variant,seed=seed,lane=lane)
                persist()
            previous[lane]=jobs['tasks'][key]['job_id']
        if 'report' not in jobs:
            deps=['afterany:'+':'.join(j['job_id'] for j in jobs['tasks'].values())]
            jobs['report']=submit('MB3_report',['aggregate'],jobs['lane_nodes'][0],deps,hours=1)
            persist()
        jobs['account_jobs_after_submission']=active_jobs()
        jobs['status']='submitted';persist()
        print('TWO_GPU_BATCH_SUBMITTED',json.dumps(jobs),flush=True)


if __name__=='__main__':
    main()
