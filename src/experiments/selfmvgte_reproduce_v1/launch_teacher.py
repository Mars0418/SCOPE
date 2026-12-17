"""Audit and submit one real multi-GPU teacher task, with durable registration."""
import argparse
import fcntl
import json
import re
import shlex
import shutil
import subprocess

from .launch_diagnostics import ROOT, REGISTRY, account, atomic
from experiments.selfmvgte_paper_v2.common import digest

BASE = ROOT / 'outputs/selfmvgte_reproduce_v1/distributed_teacher_v1'


def main(args):
    BASE.mkdir(parents=True, exist_ok=True)
    with (REGISTRY / 'scheduler.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        before = account()
        assert all(j['request'] and set(j['request']) <= {'gpu03', 'gpu07'}
                   for j in before['jobs'] if j['state'] == 'PENDING')
        if args.stage == 'mixed-smoke':
            key = 'mixed_check'; module = 'mixed_teacher'; command_args = ['smoke']; minutes = 20
        elif args.stage=='inference-smoke':
            key='inference_check';module='inference_smoke';command_args=[];minutes=20
        elif args.stage == 'gf':
            key = f'gf_{args.variant}'; module = 'distributed_teacher'
            command_args = ['gf', '--variant', args.variant, '--epochs', '15']; minutes = 720
            # A human-readable, source-validation-only decision must exist
            # before the expensive continuation is commissioned.
            decision = json.loads((BASE / 'gf_decision.json').read_text())
            assert args.variant in decision['continue_variants']
            for variant in ['T00', 'T01', 'T02', 'T03']:
                p = ROOT / 'outputs/selfmvgte_reproduce_v1/source_probes' / variant
                assert json.loads((p / 'status.json').read_text())['status'] == 'probe_complete'
                assert json.loads((p / 'history.json').read_text()) == decision['probe_histories'][variant]
        else:
            finish=args.stage=='mixed-finish'
            key = f'mixed_{args.variant}_{args.lr_mode}_'+('finish' if finish else 'pilot')
            module = 'mixed_teacher'; minutes = 720 if finish else 120
            command_args = ['train','--variant',args.variant,'--lr-mode',args.lr_mode,'--epochs','8' if finish else '1']
        jobsfile = BASE / 'jobs.json'
        jobs = json.loads(jobsfile.read_text()) if jobsfile.exists() else {}
        if (BASE / 'smoke_job.json').exists():
            jobs['gradient_check'] = json.loads((BASE / 'smoke_job.json').read_text())
        if key in jobs:
            print('ALREADY_REGISTERED', key, json.dumps(jobs[key])); return
        if args.stage=='mixed-finish':
            decision=json.loads((BASE/'mixed/recipe_decision.json').read_text())
            assert decision['variant']==args.variant and decision['lr_mode']==args.lr_mode
            assert decision['selection_data']=='GF/VAT source validation only; no MVGT GT or source test'
            for mode in ['paper_uniform','upstream_inout']:
                d=BASE/'mixed'/args.variant/mode
                assert json.loads((d/'history.json').read_text())==decision['pilot_histories'][mode]
                status=json.loads((d/'status.json').read_text())
                assert status['status']=='partial' and status['epochs']==1
                assert status['config_sha256']==digest(d/'config.json')
                assert status['checkpoint_sha256']==digest(d/'best_loss.pt')
            configuration=json.loads((BASE/'mixed'/args.variant/args.lr_mode/'config.json').read_text())
            assert configuration['world_size']==args.gpus,'Resume with the original pilot world size'
        dependencies=[]
        if args.stage=='mixed-pilot':
            preflight=json.loads((BASE/'mixed/preflight.json').read_text())
            assert preflight['status']=='passed'
            assert preflight['sources']['mixed_teacher.py']==digest(ROOT/'src/experiments/selfmvgte_reproduce_v1/mixed_teacher.py')
            gfjob=jobs['gf_'+args.variant]
            raw=subprocess.run(['scontrol','show','job','-dd',gfjob['id']],capture_output=True,text=True)
            match=re.search(r'JobState=(\w+)',raw.stdout)
            if match and match.group(1) in ['RUNNING','PENDING','CONFIGURING','COMPLETING']:
                dependencies=[gfjob['id']]
            else:
                # An expired Slurm job is not a failed training when durable
                # completion and its selected checkpoint checksum agree.
                gfdir=BASE/args.variant/'gf'
                complete=json.loads((gfdir/'status.json').read_text())
                assert complete['status']=='gf_complete' and complete['epoch']==15
                assert complete['best_loss_checkpoint_sha256']==digest(gfdir/'best_loss.pt')
        capacity = {}
        used = {}
        for node, raw in before['nodes'].items():
            allocation = re.search(r'AllocTRES=([^\n]*)', raw).group(1)
            match = re.search(r'(?:^|,)gres/gpu=(\d+)', allocation)
            used[node] = int(match.group(1)) if match else 0
            cpu = int(re.search(r'CPUAlloc=(\d+)', raw).group(1))
            mem = int(re.search(r'AllocMem=(\d+)', raw).group(1))
            total_mem = int(re.search(r'RealMemory=(\d+)', raw).group(1))
            capacity[node] = min(8-used[node], (128-cpu)//4, (total_mem-mem)//16384)
        fit = [node for node in capacity if capacity[node] >= args.gpus]
        if args.node:
            node = args.node
        elif fit:
            node = max(fit, key=lambda n: used[n])
        else:
            # Choose the authorized node closest to accommodating one genuine
            # DDP task; independent folds/seeds impose no dependency here.
            node = max(capacity, key=capacity.get)
        cmd = ['env', 'PYTHONPATH='+str(ROOT/'src'), 'OMP_NUM_THREADS=2', 'MKL_NUM_THREADS=2',
            'OPENBLAS_NUM_THREADS=2', 'XFORMERS_DISABLED=1', 'HF_HUB_OFFLINE=1',
            str(ROOT/'envs/selfmvgte/bin/python'), '-u', '-m', 'torch.distributed.run', '--standalone',
            '--nnodes=1', f'--nproc_per_node={args.gpus}', '-m', 'experiments.selfmvgte_reproduce_v1.'+module] + command_args
        wrapped=[str(ROOT/'envs/selfmvgte/bin/python'),'-u','-m','experiments.selfmvgte_reproduce_v1.run_allocated',
            '--record',str(BASE/'allocations'/(key+'_%j.json')),'--']+cmd
        submission = ['sbatch', '--parsable', '--partition=gpu', '--nodes=1', '--ntasks=1',
            '--cpus-per-task='+str(args.gpus*4), '--mem='+str(args.gpus*16)+'G',
            '--gres=gpu:rtx_5090:'+str(args.gpus), '--time='+str(minutes), '--job-name=SR_'+key,
            '--chdir='+str(ROOT/'src'), '--output='+str(BASE/(key+'_%j.log'))]
        submission += ['--nodelist='+node, '--wrap', shlex.join(wrapped)]
        if dependencies:
            submission[1:1]=['--dependency=afterok:'+':'.join(dependencies),'--kill-on-invalid-dep=yes']
        atomic(BASE/(key+'_account_before.json'), before)
        jid = subprocess.check_output(submission, text=True).strip().split(';')[0]
        jobs[key] = dict(id=jid,node=node,gpus=args.gpus,dependencies=dependencies,command=cmd,
            allocation_wrapper=wrapped,
            allocation_reason=args.allocation_reason or 'Fit audited GPU/CPU/memory capacity, favor node with existing work')
        atomic(jobsfile,jobs)
        path = REGISTRY/'registry.json'; registry = json.loads(path.read_text())
        backup = BASE/(key+'_registry_before.json')
        if not backup.exists(): shutil.copy2(path,backup)
        entry = registry.setdefault('batches',{}).setdefault(str(BASE),{})
        entry.setdefault('tasks',{}).update(jobs)
        entry.update(allowed_nodes=['gpu03','gpu07'],global_gpu_limit=16,
            policy='Genuine DDP within each teacher; no artificial dependency on other independent experiments')
        atomic(path,registry); atomic(BASE/(key+'_account_after.json'),account())
        print('SUBMITTED',key,json.dumps(jobs[key]),flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser(); p.add_argument('stage',choices=['mixed-smoke','inference-smoke','gf','mixed-pilot','mixed-finish'])
    p.add_argument('--variant',choices=['T01','T02']); p.add_argument('--gpus',type=int,choices=[1,2,4,8],default=2)
    p.add_argument('--lr-mode',choices=['paper_uniform','upstream_inout'])
    p.add_argument('--node',choices=['gpu03','gpu07'])
    p.add_argument('--allocation-reason')
    args=p.parse_args()
    assert args.stage in ['mixed-smoke','inference-smoke'] or args.variant
    assert args.stage not in ['mixed-pilot','mixed-finish'] or args.lr_mode
    assert args.stage!='inference-smoke' or args.gpus==1
    assert not args.node or args.allocation_reason,'Explicit node choice requires a recorded scheduling reason'
    main(args)
