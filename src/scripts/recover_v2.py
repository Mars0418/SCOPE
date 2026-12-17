"""Verify exact retry before cancelling only this pipeline's slow original jobs."""
import json
from pathlib import Path
import subprocess
import torch
from cvgte.training import atomic_json
ROOT=Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project')
out=ROOT/'outputs/compare_full_v2';src=ROOT/'src'
target=out/'infra_recovery_v2.json'
if target.exists(): raise SystemExit('Recovery already switched; do not dispatch duplicates')
old=json.loads((out/'gt/history.json').read_text())
new=json.loads((out/'gt_retry_v2/history.json').read_text())
if min(len(old),len(new))<7: raise SystemExit('Retry has not yet reproduced seven epochs')
for a,b in zip(old[:7],new[:7]):
    for key in ['epoch','train','val','order_sha256','sampling_seed_sha256']:
        assert a[key]==b[key],('retry mismatch',a['epoch'],key)
a=torch.load(out/'gt/best.pt',map_location='cpu',weights_only=True)
b=torch.load(out/'gt_retry_v2/best.pt',map_location='cpu',weights_only=True)
for key in ['config','initial_state_sha256','paired_manifest_sha256','seed']:
    assert a[key]==b[key],key
state_compared=a['epoch']==b['epoch']
state_equal=None
if state_compared:
    for name,value in a['state_dict'].items():
        assert torch.equal(value,b['state_dict'][name]),name
    state_equal=True
expected={'3099':'v2_train_gt','3100':'v2_evaluate','3101':'v2_final_audit'}
for job,name in expected.items():
    state=subprocess.check_output(['scontrol','show','job',job],text=True)
    assert 'UserId=hanyt22(' in state and 'JobName='+name in state,(job,'identity mismatch')
    assert 'JobState=RUNNING' in state if job=='3099' else 'JobState=PENDING' in state,(job,'unexpected state')
report={'reason':'original GT CPU busy with GPU idle; epoch 7 took about 683s; root cause not established',
    'old_gt_job':'3099','retry_gt_job':'3102','gt_actual_directory':str(out/'gt_retry_v2'),
    'old_gt_artifacts_preserved':str(out/'gt'),'verified_identical_epochs':7,
    'best_state_tensors_identical':state_equal,'best_state_tensors_compared':state_compared,
    'current_best_epochs':{'original':a['epoch'],'retry':b['epoch']},
    'protocol_changed':False,
    'cancelled_only_pipeline_jobs':list(expected)}
atomic_json(target,report)
subprocess.run(['scancel','3100','3101','3099'],check=True)
state=json.loads((out/'gt/run.json').read_text())
state.update(status='cancelled_infrastructure',actual_run=str(out/'gt_retry_v2'),
    reason=report['reason'],artifacts_preserved=True)
atomic_json(out/'gt/run.json',state)
def submit(name,args,dependencies):
    command=['sbatch','--parsable','--job-name='+name,'--nodelist=gpu07',
        '--dependency=afterok:'+':'.join(dependencies),'--output='+str(out/(name+'-%j.log')),
        str(src/'scripts/v2.sbatch')]+args
    return subprocess.check_output(command,text=True).strip().split(';')[0]
job=submit('v2_evaluate_recovery',[
    '-m','cvgte.cli','--config',str(src/'configs/mvgt_train_v2.json'),'evaluate',
    '--manifest',str(out/'paired_manifest.jsonl'),'--labels2d',str(ROOT/'outputs/mvgt_preprocessed_full_v2/labels2d.jsonl'),
    '--evaluation-labels',str(ROOT/'outputs/mvgt_preprocessed_full_v2/evaluation_only.jsonl'),
    '--pseudo-checkpoint',str(out/'pseudo/best.pt'),'--gt-checkpoint',str(out/'gt_retry_v2/best.pt'),
    '--output',str(out/'evaluation'),'--device','cuda'],['3098','3102'])
report['evaluation_job']=job;atomic_json(target,report)
job=submit('v2_audit_recovery',[str(src/'scripts/finalize_v2.py')],[job])
report['final_audit_job']=job;atomic_json(target,report)
print(json.dumps(report,indent=2),flush=True)
