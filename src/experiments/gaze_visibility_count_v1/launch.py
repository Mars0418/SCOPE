"""88-run visibility and count study; no application GPU concurrency cap."""
import argparse
import fcntl
import json
import os
import shlex
import subprocess
from . import inputs as inp

PYTHON=inp.ROOT/'envs/selfmvgte/bin/python'
MODULE='experiments.gaze_visibility_count_v1.run'
SHARDS=32


def submit(name,args,dependency=None,gpu=False,array=None,hours=24):
    logs=inp.OUT/'logs';logs.mkdir(parents=True,exist_ok=True)
    cmd=['sbatch','--parsable','--partition=gpu','--nodes=1','--ntasks=1',
        '--cpus-per-task='+('4' if gpu else '2'),'--mem='+('32G' if gpu else '8G'),
        f'--time={hours}:00:00','--job-name='+name,'--chdir='+str(inp.ROOT/'src'),
        '--output='+str(logs/(name+'_%A_%a.log'))]
    if gpu:cmd+=['--gres=gpu:rtx_5090:1']
    if array:cmd+=['--array='+array]
    if dependency:cmd+=['--dependency='+dependency,'--kill-on-invalid-dep=yes']
    env=dict(PYTHONPATH=str(inp.ROOT/'src'),CUBLAS_WORKSPACE_CONFIG=':4096:8',
        OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',HF_HUB_OFFLINE='1',XFORMERS_DISABLED='1')
    command=shlex.join(['env']+[f'{k}={v}' for k,v in env.items()]+[str(PYTHON),'-u']+args)
    jid=subprocess.check_output(cmd+['--wrap',command],text=True).strip().split(';')[0]
    assert jid.isdigit();print('SUBMITTED',name,jid,flush=True);return jid


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['launch','smoke','task','prepare']);a=p.parse_args()
    inp.OUT.mkdir(parents=True,exist_ok=True);path=inp.OUT/'jobs.json'
    if a.stage in ['task','prepare']:
        jobs=json.loads(path.read_text());i=int(os.environ['SLURM_ARRAY_TASK_ID'])
        if a.stage=='task':
            t=jobs['tasks'][i];args=['task','--fold',t['fold'],'--variant',t['variant'],'--seed',str(t['seed'])]
        else:args=['prepare','--fold',inp.FOLDS[i//SHARDS],'--shard',str(i%SHARDS),'--shards',str(SHARDS)]
        subprocess.run([str(PYTHON),'-u','-m',MODULE]+args,check=True);return
    with (inp.OUT/'launcher.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);inp.freeze()
        jobs=json.loads(path.read_text()) if path.exists() else dict(formal_runs=88,concurrency_limit=None,
            tasks=[dict(variant=v,fold=f,seed=s) for is1200 in [True,False] for s in [42,43] for v in inp.VARIANTS if (inp.VARIANTS[v]['budget']==1200)==is1200 for f in inp.FOLDS])
        save=lambda:inp.atomic_json(path,jobs)
        save()
        if 'smoke' not in jobs:
            jobs['smoke']=submit('Count_smoke',['-m',MODULE,'smoke'],gpu=True,hours=2);save()
        if a.stage=='smoke':return
        if 'array1200' not in jobs:
            jobs['array1200']=submit('Count_1200',['-m','experiments.gaze_visibility_count_v1.launch','task'],
                'afterok:'+jobs['smoke'],gpu=True,array='0-15');save()
        if 'prepare' not in jobs:
            jobs['prepare']=submit('Count_inputs',['-m','experiments.gaze_visibility_count_v1.launch','prepare'],
                'afterok:'+jobs['smoke'],array=f'0-{4*SHARDS-1}%32',hours=24);save()
        if 'finalize' not in jobs:
            jobs['finalize']=submit('Count_ready',['-m',MODULE,'finalize','--shards',str(SHARDS)],
                'afterok:'+jobs['prepare'],hours=1);save()
        if 'preflight' not in jobs:
            jobs['preflight']=submit('Count_check',['-m',MODULE,'preflight'],
                'afterok:'+jobs['finalize'],gpu=True,hours=2);save()
        if 'array' not in jobs:
            jobs['array']=submit('Count_train',['-m','experiments.gaze_visibility_count_v1.launch','task'],
                'afterok:'+jobs['preflight'],gpu=True,array=f'16-{len(jobs["tasks"])-1}');save()
        if 'report' not in jobs:
            jobs['report']=submit('Count_report',['-m',MODULE,'aggregate'],'afterok:'+jobs['array1200']+':'+jobs['array'],hours=2);save()
        print(json.dumps({k:v for k,v in jobs.items() if k!='tasks'},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
