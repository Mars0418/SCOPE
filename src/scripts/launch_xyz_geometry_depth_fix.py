"""Post-review depth pixel-center recovery; preserves pre-fix run artifacts."""
import json,subprocess
from pathlib import Path
from cvgte.training import atomic_json
ROOT=Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project');OUT=ROOT/'outputs/dino_xyz_geometry_gt_v1'
if (OUT/'jobs_depth_center_fix.json').exists():raise RuntimeError('Post-fix chain already submitted')
running=subprocess.run(['squeue','-h','-j','3283','-o','%i'],text=True,capture_output=True).stdout.strip()
if running:raise RuntimeError('Pre-fix trainer must be stopped before archiving/restarting')
for name in ('gt','smoke.json','protocol.json'):
    old=OUT/name
    archived=OUT/({'gt':'gt_pre_depth_center_fix','smoke.json':'smoke_pre_depth_center_fix.json','protocol.json':'protocol_pre_depth_center_fix.json'}[name])
    if archived.exists():raise RuntimeError('Archive exists; avoid overwrite: '+str(archived))
    if old.exists():old.rename(archived)
def submit(name,args,deps=()):
    cmd=['sbatch','--parsable','--job-name='+name,'--output='+str(OUT/(name+'-%j.log'))]
    if deps:cmd+=['--dependency=afterok:'+':'.join(map(str,deps))]
    cmd+=[str(ROOT/'src/scripts/xyz_geometry.sbatch')]+args
    return int(subprocess.run(cmd,text=True,capture_output=True,check=True).stdout.strip().split(';')[0])
smoke=submit('xyz_geo_depthfix_fit8',['-m','cvgte.xyz_geometry_experiment','smoke'])
training=submit('xyz_geo_depthfix_train',['-m','cvgte.xyz_geometry_experiment','train'],[smoke])
evaluation=submit('xyz_geo_depthfix_eval',['-m','cvgte.xyz_geometry_experiment','evaluate'],[training])
jobs=dict(smoke=smoke,train=training,evaluation=evaluation,
    retained_coverage=3282,retained_merged_inputs=3281,archived_pre_fix_epoch1=True,
    reason='Confirmed depth grid integer pixel-center correction only; fixed candidate bounds/sigma/lambda/output unchanged',
    source_lock='Fresh smoke locks sources, GT2D, init, direct/prior/depth provenance and manifest through eval')
atomic_json(OUT/'jobs_depth_center_fix.json',jobs);print(json.dumps(jobs),flush=True)
