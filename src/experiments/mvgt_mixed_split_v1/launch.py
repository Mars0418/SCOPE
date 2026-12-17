"""Pin every CPU/GPU job to gpu01 or gpu03; submit only two authorized training runs."""
import fcntl
import json
import os
import re
import shlex
import subprocess
from . import inputs as inp

MODULE='experiments.mvgt_mixed_split_v1.run'


def check_node_scope():
    ids=subprocess.check_output(['squeue','-u',os.environ['USER'],'-h','-o','%i'],text=True).split()
    for jid in ids:
        detail=subprocess.check_output(['scontrol','show','job',jid,'-o'],text=True)
        match=re.search(r'\bReqNodeList=(\S+)',detail)
        assert match and match.group(1) in inp.NODES, 'Existing job has a different/unspecified node scope: '+jid


def submit(name,args,node,dependency=None,gpu=False,array=None,hours=4):
    assert node in inp.NODES
    logs=inp.OUT/'logs';logs.mkdir(parents=True,exist_ok=True)
    cmd=['sbatch','--parsable','--partition=gpu','--nodes=1','--ntasks=1','--nodelist='+node,
         '--cpus-per-task='+('4' if gpu else '2'),'--mem='+('32G' if gpu else '12G'),
         f'--time={hours}:00:00','--job-name='+name,'--chdir='+str(inp.ROOT/'src'),
         '--output='+str(logs/(name+'_%A_%a.log'))]
    if gpu:cmd+=['--gres=gpu:rtx_5090:1']
    if array:cmd+=['--array='+array]
    if dependency:cmd+=['--dependency=afterok:'+dependency,'--kill-on-invalid-dep=yes']
    command=['env','PYTHONPATH='+str(inp.ROOT/'src'),'CUBLAS_WORKSPACE_CONFIG=:4096:8',
             'OMP_NUM_THREADS=2','OPENBLAS_NUM_THREADS=2','MKL_NUM_THREADS=2','HF_HUB_OFFLINE=1','XFORMERS_DISABLED=1',
             str(inp.ROOT/'envs/selfmvgte/bin/python'),'-u','-m',MODULE]+args
    # Slurm provides this variable to the shell after it starts the preparation task.
    wrap=shlex.join(command)
    if array:wrap+=' --shard "$SLURM_ARRAY_TASK_ID"'
    jid=subprocess.check_output(cmd+['--wrap',wrap],text=True).strip().split(';')[0]
    assert jid.isdigit();print('SUBMITTED',name,jid,node,flush=True);return jid


def main():
    inp.OUT.mkdir(parents=True,exist_ok=True)
    with (inp.OUT/'launcher.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        check_node_scope();inp.freeze()
        path=inp.OUT/'jobs.json'
        jobs=json.loads(path.read_text()) if path.exists() else dict(allowed_nodes=inp.NODES,formal_training_runs=2)
        def save():inp.atomic_json(path,jobs)
        if 'prepare01' not in jobs:
            jobs['prepare01']=submit('Mix_prepare01',['prepare'],'gpu01',array='0-7%4');save()
        if 'prepare03' not in jobs:
            jobs['prepare03']=submit('Mix_prepare03',['prepare'],'gpu03',array='8-15%4');save()
        if 'finalize' not in jobs:
            jobs['finalize']=submit('Mix_ready',['finalize'],'gpu01',dependency=jobs['prepare01']+':'+jobs['prepare03']);save()
        if 'preflight' not in jobs:
            jobs['preflight']=submit('Mix_check',['preflight'],'gpu01',dependency=jobs['finalize'],gpu=True);save()
        for variant,node in zip(inp.VARIANTS,inp.NODES):
            if variant not in jobs:
                jobs[variant]=submit('Mix_'+variant,['task','--variant',variant],node,dependency=jobs['preflight'],gpu=True,hours=24);save()
        if 'report' not in jobs:
            jobs['report']=submit('Mix_report',['aggregate'],'gpu01',dependency=jobs['F01']+':'+jobs['F08']);save()
        print(json.dumps(jobs),flush=True)


if __name__=='__main__':main()
