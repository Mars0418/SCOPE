"""One-time recovery of only the initial deterministic-sampling failed chain."""
import json,subprocess
from pathlib import Path
ROOT=Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project');OUT=ROOT/'outputs/dino_xyz_geometry_gt_v1'
if (OUT/'jobs_recovery.json').exists():raise RuntimeError('Recovery jobs already submitted')
if not json.loads((OUT/'smoke.json').read_text()).get('passed'):raise RuntimeError('Recovered smoke must pass')
def submit(name,command,dependencies):
    cmd=['sbatch','--parsable','--job-name='+name,'--output='+str(OUT/(name+'-%j.log')),
        '--dependency=afterok:'+':'.join(map(str,dependencies)),str(ROOT/'src/scripts/xyz_geometry.sbatch'),
        '-m','cvgte.xyz_geometry_experiment',command]
    return int(subprocess.run(cmd,text=True,capture_output=True,check=True).stdout.strip().split(';')[0])
smoke_coverage=submit('xyz_geo_cov8_retry','coverage-smoke',[3272])
coverage=submit('xyz_geo_coverage_retry','coverage',[3268,smoke_coverage])
train=submit('xyz_geo_train_retry','train',[coverage,3272])
evaluation=submit('xyz_geo_eval_retry','evaluate',[train])
jobs=dict(smoke=3272,smoke_coverage=smoke_coverage,prepare=3268,coverage=coverage,train=train,evaluation=evaluation,
    replaced_failed_initial_jobs=[3266,3267,3269,3270,3271],
    reason='Exact deterministic bilinear gather replaced unsupported grid_sample CUDA backward; data cache unchanged')
(OUT/'jobs_recovery.json').write_text(json.dumps(jobs,indent=2)+'\n');print(json.dumps(jobs),flush=True)
