"""Submit isolated, dependency-gated XYZ jobs; never alter v1/v2 jobs."""
import json
import subprocess
from pathlib import Path

ROOT=Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project')
OUT=ROOT/'outputs/dino_xyz_v1'
SRC=ROOT/'src'
OUT.mkdir(exist_ok=True)
def submit(name,args,dependencies=()):
    command=['sbatch','--parsable','--job-name='+name,
             '--output='+str(OUT/(name+'-%j.log'))]
    if dependencies:command+=['--dependency=afterok:'+':'.join(map(str,dependencies))]
    command+=[str(SRC/'scripts/xyz.sbatch')]+args
    result=subprocess.run(command,text=True,capture_output=True,check=True)
    return int(result.stdout.strip().split(';')[0])
if (OUT/'jobs.json').exists():
    raise RuntimeError('XYZ job chain already exists; inspect before submitting duplicates')
entry=['-m','cvgte.xyz_experiment']
smoke=submit('xyz_smoke',entry+['prepare-smoke'])
fit=submit('xyz_overfit',entry+['smoke'],[smoke])
prepare=submit('xyz_prepare',entry+['prepare'],[fit])
pseudo=submit('xyz_pseudo',entry+['train','--source','pseudo'],[prepare])
gt=submit('xyz_gt',entry+['train','--source','gt'],[prepare])
evaluation=submit('xyz_evaluate',entry+['evaluate'],[pseudo,gt])
jobs=dict(prepare_smoke=smoke,overfit=fit,prepare_full=prepare,pseudo=pseudo,gt=gt,evaluation=evaluation)
(OUT/'jobs.json').write_text(json.dumps(jobs,indent=2)+'\n')
print(json.dumps(jobs),flush=True)
