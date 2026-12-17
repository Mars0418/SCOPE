"""One-shot server pipeline dispatcher; not a recurring monitor."""
import json
from pathlib import Path
import subprocess
import sys
from cvgte.training import atomic_json,file_hash
ROOT=Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project')
src=ROOT/'src';data=ROOT/'outputs/mvgt_preprocessed_full_v2';out=ROOT/'outputs/compare_full_v2'
out.mkdir(parents=True,exist_ok=True);data.mkdir(parents=True,exist_ok=True)
ledger=out/'pipeline_jobs.json'
if ledger.exists():
    print(ledger.read_text());raise SystemExit('Already dispatched; inspect existing jobs before resuming')
for source in ['pseudo','gt']:
    smoke=json.loads((ROOT/'outputs/compare_smoke_v2'/('smoke_'+source+'.json')).read_text())
    if not smoke['training_uses_jitter'] or smoke['fixed_probe_loss_after']>=smoke['fixed_probe_loss_before']:
        raise RuntimeError('Smoke optimization gate failed: '+source)
provenance=json.loads((ROOT/'outputs/mvgt_preprocessed_smoke_v2/provenance.json').read_text())
for name,digest in provenance['source_sha256'].items():
    if file_hash(src/'cvgte'/name)!=digest: raise RuntimeError('Smoke source changed: '+name)
subprocess.run([sys.executable,str(src/'scripts/prepare_mvgt.py'),'--config',str(src/'configs/mvgt_preprocess_v2.json'),
    '--output',str(data),'--index-only'],check=True)
report={'configuration_sha256':file_hash(src/'configs/mvgt_preprocess_v2.json'),
    'training_configuration_sha256':file_hash(src/'configs/mvgt_train_v2.json'),
    'code_sha256':{p.name:file_hash(p) for p in (src/'cvgte').glob('*.py')},
    'gate':'17 unit tests + real 13/14 preprocessing + paired jitter 12-step optimization',
    'jobs':{},'data_directory':str(data),'comparison_directory':str(out)}
def submit(name,arguments,dependency=None,node='gpu09'):
    command=['sbatch','--parsable','--job-name='+name,'--nodelist='+node,
        '--output='+str(out/(name+'-%j.log'))]
    if dependency: command.append('--dependency=afterok:'+':'.join(map(str,dependency)))
    command += [str(src/'scripts/v2.sbatch')]+arguments
    job=subprocess.check_output(command,text=True).strip().split(';')[0]
    report['jobs'][name]=job
    atomic_json(ledger,report)
    print(name,job,flush=True)
    return job
scenes=[]
for scene in ['Commons','Kitchen','Lab','Shop']:
    scenes.append(submit('v2_preprocess_'+scene,[
        str(src/'scripts/prepare_mvgt_scene.py'),'--config',str(src/'configs/mvgt_preprocess_v2.json'),
        '--input-file',str(data/'inputs.jsonl'),'--output',str(data/'shards'/scene),'--scene',scene]))
merged=submit('v2_merge_compare',[str(src/'scripts/merge_compare_v2.py')],scenes)
trains=[]
for source in ['pseudo','gt']:
    trains.append(submit('v2_train_'+source,[
        '-m','cvgte.cli','--config',str(src/'configs/mvgt_train_v2.json'),'train',
        '--comparison',str(out/'comparison.json'),'--source',source,
        '--output',str(out/source),'--device','cuda'],[merged],node='gpu08'))
submit('v2_evaluate',[
    '-m','cvgte.cli','--config',str(src/'configs/mvgt_train_v2.json'),'evaluate',
    '--manifest',str(out/'paired_manifest.jsonl'),'--labels2d',str(data/'labels2d.jsonl'),
    '--evaluation-labels',str(data/'evaluation_only.jsonl'),
    '--pseudo-checkpoint',str(out/'pseudo/best.pt'),'--gt-checkpoint',str(out/'gt/best.pt'),
    '--output',str(out/'evaluation'),'--device','cuda'],trains,node='gpu08')
print(json.dumps(report,indent=2),flush=True)
