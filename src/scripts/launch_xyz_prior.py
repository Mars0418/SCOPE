"""Dependency-gated GT-only prior jobs. Never stops or edits other jobs."""
import json
import subprocess
from pathlib import Path
from cvgte.training import atomic_json
ROOT=Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project');OUT=ROOT/'outputs/dino_xyz_prior_gt_v1';SRC=ROOT/'src'
OUT.mkdir(exist_ok=True)
if (OUT/'jobs.json').exists(): raise RuntimeError('Prior jobs already exist; no duplicate submission')
def submit(name,command,dependencies=()):
    arguments=['sbatch','--parsable','--job-name='+name,'--output='+str(OUT/(name+'-%j.log'))]
    if dependencies: arguments+=['--dependency=afterok:'+':'.join(map(str,dependencies))]
    arguments+=[str(SRC/'scripts/xyz_prior.sbatch')]+command
    result=subprocess.run(arguments,text=True,capture_output=True,check=True)
    return int(result.stdout.strip().split(';')[0])
tests=submit('xyz_prior_tests',['-m','unittest','discover','-s','tests','-v'])
prepare=submit('xyz_prior_cache',['-m','cvgte.xyz_prior_experiment','prepare'],[tests])
smoke=submit('xyz_prior_smoke',['-m','cvgte.xyz_prior_experiment','smoke'],[prepare])
train=submit('xyz_prior_gt',['-m','cvgte.xyz_prior_experiment','train'],[smoke])
evaluate=submit('xyz_prior_eval',['-m','cvgte.xyz_prior_experiment','evaluate'],[train])
jobs=dict(tests=tests,prepare=prepare,smoke=smoke,train=train,evaluate=evaluate)
atomic_json(OUT/'jobs.json',jobs);print(json.dumps(jobs),flush=True)
