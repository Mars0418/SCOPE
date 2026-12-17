"""Replace pending loss-selected jobs, retain input jobs, share two-GPU lock."""
import fcntl
import json
import shlex
import shutil
import subprocess
from . import inputs as inp
from experiments.gaze_mixed400_v1.launch import active_jobs,REGISTRY

MODULE='experiments.gaze_mixed400_best3d_v1.run'

def submit(name,args,deps=(),gpu=False,hours=12):
    logs=inp.OUT/'logs';logs.mkdir(exist_ok=True)
    cmd=['sbatch','--parsable','--partition=gpu','--nodes=1','--ntasks=1','--nodelist=gpu03',
        '--cpus-per-task='+('4' if gpu else '2'),'--mem='+('32G' if gpu else '12G'),
        f'--time={hours}:00:00','--job-name=M4003D_'+name,'--chdir='+str(inp.ROOT/'src'),
        '--output='+str(logs/(name+'_%j.log'))]
    if gpu:cmd+=['--gres=gpu:rtx_5090:1']
    if deps:cmd+=['--dependency='+','.join(deps),'--kill-on-invalid-dep=yes']
    command=['env','PYTHONPATH='+str(inp.ROOT/'src'),'OMP_NUM_THREADS=2','MKL_NUM_THREADS=2',
        'OPENBLAS_NUM_THREADS=2','HF_HUB_OFFLINE=1','XFORMERS_DISABLED=1','CUBLAS_WORKSPACE_CONFIG=:4096:8',
        str(inp.ROOT/'envs/selfmvgte/bin/python'),'-u','-m',MODULE]+list(args)
    jid=subprocess.check_output(cmd+['--wrap',shlex.join(command)],text=True).strip().split(';')[0]
    assert jid.isdigit();print('SUBMITTED',name,jid,flush=True)
    return dict(id=jid,node='gpu03',gpus=int(gpu),dependencies=list(deps))

def main():
    with (REGISTRY/'scheduler.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        before=active_jobs();inp.freeze()
        path=inp.OUT/'jobs.json';oldpath=inp.parent.OUT/'jobs.json';rp=REGISTRY/'registry.json'
        jobs=json.loads(path.read_text()) if path.exists() else dict(global_gpu_limit=2,allowed_nodes=inp.NODES,
            formal_training_runs=2,checkpoint_metric='validation_global_mean_distance_3d_cm',tasks={})
        old=json.loads(oldpath.read_text());registry=json.loads(rp.read_text())
        assert registry['global_gpu_limit']==2 and set(registry['allowed_nodes'])==set(inp.NODES)
        def save():
            inp.atomic_json(path,jobs);registry['batches'][str(inp.OUT)]=jobs;inp.atomic_json(rp,registry)
        if 'superseded_jobs' not in jobs:
            ids=[old['preflight']['id'],*[v['id'] for v in old['tasks'].values()],old['report']['id']]
            states={j['id']:j['state'] for j in before}
            assert all(states.get(j)=='PENDING' for j in ids),(ids,states)
            assert not list((inp.parent.OUT/inp.FOLD).glob('seed*/*/last.pt'))
            shutil.copy2(oldpath,inp.parent.OUT/'jobs.before_best3d_amendment.json')
            shutil.copy2(rp,inp.OUT/'scheduler_registry.before_amendment.json')
            subprocess.run(['scancel',*ids],check=True)
            old['superseded_training']=dict(reason='User requests best validation 3D instead of loss before training starts',
                replacement=str(inp.OUT),cancelled_job_ids=ids,input_preparation_retained=True)
            inp.atomic_json(oldpath,old);registry['batches'][str(inp.parent.OUT)]=old
            jobs['superseded_jobs']=ids;jobs['retained_input_finalize']=old['finalize']['id'];save()
        current=active_jobs();active={j['id'] for j in current}
        if 'check' not in jobs:
            jobs['check']=submit('selection_check',['selection_check'],hours=1);save()
        if 'preflight' not in jobs:
            own={v['id'] for v in jobs.values() if isinstance(v,dict) and 'id' in v}
            own.update(v['id'] for v in jobs['tasks'].values())
            # Parent input jobs already have the explicit successful-finalization gate.
            input_ids={old[k]['id'] for k in ['smoke','prepare01','prepare03','finalize']}
            external=[j['id'] for j in current if j['id'] not in own and j['id'].split('_')[0] not in input_ids]
            dependencies=['afterok:'+jobs['check']['id']]
            fid=old['finalize']['id']
            if fid in active:dependencies.append('afterok:'+fid)
            else:inp.parent.verify(prepared=True)
            if external:dependencies.append('afterany:'+':'.join(external))
            jobs['external_batch_barrier']=external
            jobs['preflight']=submit('gpu_check',['preflight'],dependencies,gpu=True,hours=2);save()
        for seed in inp.SEEDS:
            key='seed'+str(seed)
            if key not in jobs['tasks']:
                jobs['tasks'][key]=dict(submit(key,['task','--seed',str(seed)],
                    ['afterok:'+jobs['preflight']['id']],gpu=True),seed=seed);save()
        if 'report' not in jobs:
            jobs['report']=submit('report',['aggregate'],
                ['afterok:'+':'.join(v['id'] for v in jobs['tasks'].values())],hours=1);save()
        jobs['account_after']=active_jobs();jobs['status']='submitted';save()
        print('BEST3D_SUBMITTED',json.dumps({k:v for k,v in jobs.items() if k!='account_after'}),flush=True)

if __name__=='__main__':main()
