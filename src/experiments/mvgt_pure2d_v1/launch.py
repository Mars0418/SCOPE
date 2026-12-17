"""Submit 32 authorized pure-GT2D runs with no application GPU concurrency cap."""
import argparse
import fcntl
import json
import os
import shlex
import subprocess
from pathlib import Path

from experiments.mvgt_pure2d_v1 import run

OUT=run.OUT
PYTHON=run.fi.ROOT/'envs/selfmvgte/bin/python'
MODULE='experiments.mvgt_pure2d_v1.run'


def submit(name,args,dependency=None,gpu=False,array=None,hours=24):
    logs=OUT/'logs';logs.mkdir(parents=True,exist_ok=True)
    cmd=['sbatch','--parsable','--partition=gpu','--nodes=1','--ntasks=1',
         '--cpus-per-task=4','--mem=32G',f'--time={hours}:00:00','--job-name='+name,
         '--chdir='+str(run.fi.ROOT/'src'),'--output='+str(logs/(name+'_%A_%a.log'))]
    if gpu:cmd+=['--gres=gpu:rtx_5090:1']
    if array:cmd+=['--array='+array]
    if dependency:cmd+=['--dependency='+dependency,'--kill-on-invalid-dep=yes']
    env=dict(PYTHONPATH=str(run.fi.ROOT/'src'),CUBLAS_WORKSPACE_CONFIG=':4096:8',
        OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',HF_HUB_OFFLINE='1',XFORMERS_DISABLED='1')
    command=shlex.join(['env']+[f'{k}={v}' for k,v in env.items()]+[str(PYTHON),'-u']+args)
    jid=subprocess.check_output(cmd+['--wrap',command],text=True).strip().split(';')[0]
    assert jid.isdigit();print('SUBMITTED',name,jid,flush=True)
    return jid


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['launch','task']);a=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True);path=OUT/'jobs.json'
    if a.stage=='task':
        task=json.loads(path.read_text())['tasks'][int(os.environ['SLURM_ARRAY_TASK_ID'])]
        subprocess.run([str(PYTHON),'-u','-m',MODULE,'task','--fold',task['fold'],
                        '--variant',task['variant'],'--seed',str(task['seed'])],check=True)
        return
    with (OUT/'launcher.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run.freeze()
        jobs=json.loads(path.read_text()) if path.exists() else dict(formal_runs=32,
            main_table_formal_runs=96,total_including_w1_extra_seeds=108,concurrency_limit=None,
            tasks=[dict(variant=v,fold=f,seed=s) for s in [42,43] for v in run.VARIANTS for f in run.FOLDS])
        save=lambda:run.atomic_json(path,jobs)
        save()
        if 'audit' not in jobs:
            jobs['audit']=submit('MVGT_2D_audit',['-m',MODULE,'audit'],hours=4);save()
        if 'preflight' not in jobs:
            jobs['preflight']=submit('MVGT_2D_check',['-m',MODULE,'preflight'],
                'afterok:'+jobs['audit'],gpu=True,hours=3);save()
        if 'array' not in jobs:
            jobs['array']=submit('MVGT_2D_train',['-m','experiments.mvgt_pure2d_v1.launch','task'],
                'afterok:'+jobs['preflight'],gpu=True,array='0-31');save()
        if 'report' not in jobs:
            old=json.loads((run.fi.OUT/'jobs.json').read_text())['factorial_array']
            jobs['report']=submit('MVGT_12_report',['-m',MODULE,'aggregate'],
                'afterok:'+jobs['array']+':'+old,hours=3);save()
        print(json.dumps({k:v for k,v in jobs.items() if k!='tasks'},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
