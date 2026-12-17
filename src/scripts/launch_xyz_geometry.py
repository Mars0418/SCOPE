"""Submit authorized GT geometry workflow; retain old jobs and isolate results."""
import json,subprocess
from pathlib import Path
ROOT=Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project')
OUT=ROOT/'outputs/dino_xyz_geometry_gt_v1'
OUT.mkdir(exist_ok=True)
if (OUT/'jobs.json').exists():raise RuntimeError('Job chain already exists; inspect rather than duplicate')
if not json.loads((ROOT/'outputs/gazelle_prior_v1/summary.json').read_text()).get('status')=='complete':
    raise RuntimeError('Shared frozen prior must be complete')
def submit(name,args,dependencies=()):
    command=['sbatch','--parsable','--job-name='+name,'--output='+str(OUT/(name+'-%j.log'))]
    if dependencies:command+=['--dependency=afterok:'+':'.join(map(str,dependencies))]
    command+=[str(ROOT/'src/scripts/xyz_geometry.sbatch')]+args
    result=subprocess.run(command,text=True,capture_output=True,check=True)
    return int(result.stdout.strip().split(';')[0])
entry=['-m','cvgte.xyz_geometry_experiment']
smoke=submit('xyz_geo_fit8',entry+['smoke'])
smoke_coverage=submit('xyz_geo_cov8',entry+['coverage-smoke'],[smoke])
prepare=submit('xyz_geo_depth',entry+['prepare'])
coverage=submit('xyz_geo_coverage',entry+['coverage'],[prepare,smoke_coverage])
train=submit('xyz_geo_train',entry+['train'],[coverage,smoke])
evaluation=submit('xyz_geo_eval',entry+['evaluate'],[train])
jobs=dict(smoke=smoke,smoke_coverage=smoke_coverage,prepare=prepare,coverage=coverage,train=train,evaluation=evaluation)
(OUT/'jobs.json').write_text(json.dumps(jobs,indent=2)+'\n')
print(json.dumps(jobs),flush=True)
