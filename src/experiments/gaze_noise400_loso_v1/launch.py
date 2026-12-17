"""Pack eight independent fold/seed runs on gpu07; preserve existing jobs."""
import os,json,fcntl,shlex,subprocess,datetime
from . import inputs as inp
from cvgte.training import atomic_json
MODULE='experiments.gaze_noise400_loso_v1.worker'

def main():
    inp.BASE.mkdir(parents=True,exist_ok=True)
    for fold in inp.FOLDS:
        subprocess.run([str(inp.ROOT/'envs/selfmvgte/bin/python'),'-m',MODULE,'freeze'],env=dict(os.environ,MVGT_LOSO_FOLD=fold),check=True)
    registry=inp.ROOT/'outputs/two_gpu_scheduler_v1'
    with (registry/'scheduler.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        path=inp.BASE/'jobs.json';assert not path.exists(),'Already submitted; inspect jobs.json before retry'
        account=subprocess.check_output(['squeue','-u','hanyt22','-o','%.14i %.28j %.12T %.12N %.26R'],text=True)
        nodes=subprocess.check_output(['sinfo','-N','-n','gpu03,gpu07','-O','NodeList:10,StateLong:12,GresUsed:50'],text=True)
        j=dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),account_before=account,nodes_before=nodes,
            allowed_nodes=['gpu03','gpu07'],global_gpu_limit=16,packing='eight independent one-GPU workers in a single gpu07 allocation; wait for resource availability without moving existing jobs',
            prepare={},tasks=[dict(rank=i,fold=f,seed=s) for i,(f,s) in enumerate((f,s) for f in inp.FOLDS for s in inp.SEEDS)])
        logs=inp.BASE/'logs';logs.mkdir(exist_ok=True)
        env=['env','PYTHONPATH='+str(inp.ROOT/'src'),'OMP_NUM_THREADS=2','MKL_NUM_THREADS=2','OPENBLAS_NUM_THREADS=2','HF_HUB_OFFLINE=1','XFORMERS_DISABLED=1','CUBLAS_WORKSPACE_CONFIG=:4096:8']
        py=[str(inp.ROOT/'envs/selfmvgte/bin/python'),'-u','-m',MODULE]
        common=['sbatch','--parsable','--partition=gpu','--nodes=1','--nodelist=gpu07','--chdir='+str(inp.ROOT/'src')]
        def submit(name,args,command):
            cmd=common+['--job-name=LN400_'+name,'--output='+str(logs/(name+'_%j.log'))]+args+['--wrap',shlex.join(command)]
            jid=subprocess.check_output(cmd,text=True).strip().split(';')[0];assert jid.isdigit();print('SUBMITTED',name,jid,flush=True);return jid
        for f in inp.FOLDS:
            jid=submit('prepare_'+f,['--ntasks=1','--cpus-per-task=2','--mem=12G','--time=02:00:00'],env+['MVGT_LOSO_FOLD='+f]+py+['prepare'])
            j['prepare'][f]=jid;atomic_json(path,j)
        args=['--ntasks=8','--cpus-per-task=4','--mem=256G','--gres=gpu:rtx_5090:8','--gpus-per-task=rtx_5090:1','--time=12:00:00',
            '--dependency=afterok:'+':'.join(j['prepare'].values()),'--kill-on-invalid-dep=yes']
        step=['srun','--ntasks=8','--gpus-per-task=rtx_5090:1','--gpu-bind=single:1','--kill-on-bad-exit=0','--output='+str(logs/'worker_%j_%t.log')]+env+py+['task']
        j['batch']=dict(id=submit('fourfold_2seed',args,step),node='gpu07',gpus=8);atomic_json(path,j)
        j['report']=dict(id=submit('report',['--ntasks=1','--cpus-per-task=2','--mem=12G','--time=01:00:00','--dependency=afterok:'+j['batch']['id'],'--kill-on-invalid-dep=yes'],env+py+['aggregate']),node='gpu07',gpus=0)
        atomic_json(path,j)
        # Runtime scheduler registry is mutable bookkeeping, not a scientific protocol.
        rp=registry/'registry.json';r=json.loads(rp.read_text());assert r['global_gpu_limit']==16 and set(r['allowed_nodes'])=={'gpu03','gpu07'}
        import shutil
        shutil.copy2(rp,inp.BASE/'scheduler_registry.before_submission.json')
        r['batches'][str(inp.BASE)]=j;atomic_json(rp,r)
        print('LOSO_SUBMITTED',json.dumps({k:j[k] for k in ['prepare','batch','report','tasks']}),flush=True)
if __name__=='__main__':main()
