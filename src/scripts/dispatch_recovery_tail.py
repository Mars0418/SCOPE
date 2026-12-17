"""Resume only missing recovery evaluation/audit submissions after safe cancellation."""
import json
from pathlib import Path
import subprocess
from cvgte.training import atomic_json
ROOT=Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project')
out=ROOT/'outputs/compare_full_v2';src=ROOT/'src'
path=out/'infra_recovery_v2.json';report=json.loads(path.read_text())
assert report['verified_identical_epochs']==7 and not report['protocol_changed']
assert json.loads((out/'pseudo/run.json').read_text())['status']=='complete'
def submit(name,args,dependencies):
    command=['sbatch','--parsable','--job-name='+name,'--nodelist=gpu07',
        '--output='+str(out/(name+'-%j.log'))]
    if dependencies: command.append('--dependency=afterok:'+':'.join(dependencies))
    command += [str(src/'scripts/v2.sbatch')]+args
    return subprocess.check_output(command,text=True).strip().split(';')[0]
if 'evaluation_job' not in report:
    gt=json.loads((out/'gt_retry_v2/run.json').read_text())
    deps=[] if gt['status']=='complete' else ['3102']
    report['evaluation_job']=submit('v2_evaluate_recovery',[
        '-m','cvgte.cli','--config',str(src/'configs/mvgt_train_v2.json'),'evaluate',
        '--manifest',str(out/'paired_manifest.jsonl'),'--labels2d',str(ROOT/'outputs/mvgt_preprocessed_full_v2/labels2d.jsonl'),
        '--evaluation-labels',str(ROOT/'outputs/mvgt_preprocessed_full_v2/evaluation_only.jsonl'),
        '--pseudo-checkpoint',str(out/'pseudo/best.pt'),'--gt-checkpoint',str(out/'gt_retry_v2/best.pt'),
        '--output',str(out/'evaluation'),'--device','cuda'],deps)
    atomic_json(path,report)
if 'final_audit_job' not in report:
    report['final_audit_job']=submit('v2_audit_recovery',[str(src/'scripts/finalize_v2.py')],[report['evaluation_job']])
    atomic_json(path,report)
report['submission_recovery_note']='Completed pseudo job had aged out of Slurm dependency registry; verified complete from locked run artifact and omitted obsolete dependency.'
atomic_json(path,report)
print(json.dumps(report,indent=2),flush=True)
