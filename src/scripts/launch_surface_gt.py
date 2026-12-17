
"""Dispatch only GT-supervised Pi3X uniform/mixed full experiments after smoke gates."""
import json,subprocess
from pathlib import Path
from cvgte.surface_experiment import ROOT,OUT,path,configuration
from cvgte.training import atomic_json
directory=path(False);directory.mkdir(parents=True,exist_ok=True)
reportpath=directory/'jobs.json'
if reportpath.exists():print(reportpath.read_text());raise SystemExit('Already dispatched; inspect jobs before reusing')
smoke=json.loads((path(True)/'smoke_training.json').read_text())
if set(smoke)!={'uniform','surface_mixed'} or any(x['fixed_loss_after']>=x['fixed_loss_before'] for x in smoke.values()):raise RuntimeError('GT-only smoke gate failed')
report=dict(GT_only=True,geometry='Pi3X',sam3=False,jobs={},config=configuration())
def submit(name,args,dependencies=None):
    cmd=['sbatch','--parsable','--job-name='+name,'--output='+str(directory/(name+'-%j.log'))]
    if dependencies:cmd.append('--dependency=afterok:'+':'.join(dependencies))
    cmd += [str(ROOT/'src/scripts/v2.sbatch')]+args
    job=subprocess.check_output(cmd,text=True).strip().split(';')[0]
    report['jobs'][name]=job;atomic_json(reportpath,report);print(name,job,flush=True)
    return job
preps=[submit('surf_prepare_'+scene,['-m','cvgte.surface_experiment','prepare','--scene',scene]) for scene in ['Commons','Kitchen','Lab','Shop']]
setup=submit('surf_setup',['scripts/surface_sampling_setup.py'],preps)
trains=[submit('surf_gt_'+strategy,['-m','cvgte.surface_experiment','train','--strategy',strategy],[setup]) for strategy in ['uniform','surface_mixed']]
submit('surf_gt_evaluate',['-m','cvgte.surface_experiment','evaluate'],trains)
print(json.dumps(report,indent=2))
