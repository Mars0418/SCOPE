"""Reserve the four free GPUs together; run one independent experiment on each."""
import os,json,fcntl,shlex,subprocess
from pathlib import Path
from cvgte.training import atomic_json,file_hash
from . import inputs as inp
BASE=inp.ROOT/'outputs/gaze_mixed400_noise_v1'
MODULE='experiments.gaze_mixed400_noise_v1.worker'

def main():
    BASE.mkdir(exist_ok=True)
    with (inp.ROOT/'outputs/two_gpu_scheduler_v1/scheduler.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        jpath=BASE/'jobs.json'
        assert not jpath.exists(),'Already submitted; inspect before resubmission'
        account=subprocess.check_output(['squeue','-u','hanyt22','-o','%.12i %.30j %.12T %.15N %.24S %.30R'],text=True)
        node=subprocess.check_output(['scontrol','show','node','gpu07','-d'],text=True)
        print(account,flush=True)
        for level in ['N025','N050']:
            env=dict(os.environ,MVGT_NOISE_LEVEL=level)
            subprocess.run([str(inp.ROOT/'envs/selfmvgte/bin/python'),'-m',MODULE,'freeze'],env=env,check=True)
        logs=BASE/'logs';logs.mkdir(exist_ok=True)
        environment=['env','PYTHONPATH='+str(inp.ROOT/'src'),'OMP_NUM_THREADS=2','MKL_NUM_THREADS=2','OPENBLAS_NUM_THREADS=2','HF_HUB_OFFLINE=1','XFORMERS_DISABLED=1','CUBLAS_WORKSPACE_CONFIG=:4096:8']
        worker=environment+[str(inp.ROOT/'envs/selfmvgte/bin/python'),'-u','-m',MODULE,'task']
        cmd=['sbatch','--parsable','--partition=gpu','--nodes=1','--nodelist=gpu07','--ntasks=4','--cpus-per-task=4','--mem=128G','--gres=gpu:rtx_5090:4','--gpus-per-task=1','--time=12:00:00','--job-name=M400_noise_2x2','--chdir='+str(inp.ROOT/'src'),'--output='+str(logs/'batch_%j.log')]
        step=['srun','--ntasks=4','--gpus-per-task=1','--gpu-bind=single:1','--kill-on-bad-exit=0','--output='+str(logs/'worker_%j_%t.log')]+worker
        jid=subprocess.check_output(cmd+['--wrap',shlex.join(step)],text=True).strip().split(';')[0]
        jobs=dict(batch_job=jid,node='gpu07',gpus=4,expected_free_gpu_indices=[2,3,6,7],actual_indices='verify after RUNNING',
            tasks=[dict(rank=i,level=lev,seed=s) for i,(lev,s) in enumerate([('N025',42),('N025',43),('N050',42),('N050',43)])],
            policy='Reserve 4 GPUs together, one per independent worker. Release batch when all workers finish; Slurm chooses physical indices.',account_before=account,node_before=node,reports={})
        atomic_json(jpath,jobs);print('BATCH_SUBMITTED',jid,flush=True)
        for level in ['N025','N050']:
            report=environment+['MVGT_NOISE_LEVEL='+level,str(inp.ROOT/'envs/selfmvgte/bin/python'),'-u','-m',MODULE,'aggregate']
            cmd=['sbatch','--parsable','--partition=gpu','--nodes=1','--nodelist=gpu07','--ntasks=1','--cpus-per-task=2','--mem=12G','--time=01:00:00','--job-name=M400_noise_'+level+'_report','--chdir='+str(inp.ROOT/'src'),'--dependency=afterok:'+jid,'--kill-on-invalid-dep=yes','--output='+str(logs/(level+'_report_%j.log'))]
            rid=subprocess.check_output(cmd+['--wrap',shlex.join(report)],text=True).strip().split(';')[0]
            jobs['reports'][level]=rid;atomic_json(jpath,jobs);print('REPORT_SUBMITTED',level,rid,flush=True)
if __name__=='__main__':main()
