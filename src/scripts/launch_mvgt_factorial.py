"""Submit the authorized 64 factorial runs and 12 historical W1 seed runs."""
import argparse
import fcntl
import json
import shlex
import subprocess
from pathlib import Path

ROOT = Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project')
OUT = ROOT / 'outputs/mvgt_factorial_v1'
PYTHON = ROOT / 'envs/selfmvgte/bin/python'
FOLDS = ['Commons', 'Kitchen', 'Lab', 'Shop']


def save(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(path)


def submit(name, args, dependency=None, gpu=False, array=None, hours=24):
    logs = OUT / 'logs'
    logs.mkdir(parents=True, exist_ok=True)
    cmd = ['sbatch', '--parsable', '--partition=gpu', '--nodes=1', '--ntasks=1',
           '--cpus-per-task=4', '--mem=32G', f'--time={hours}:00:00',
           '--job-name=' + name, '--chdir=' + str(ROOT / 'src'),
           '--output=' + str(logs / (name + '_%A_%a.log'))]
    if gpu:
        cmd += ['--gres=gpu:rtx_5090:1']
    if array:
        cmd += ['--array=' + array]
    if dependency:
        cmd += ['--dependency=' + dependency, '--kill-on-invalid-dep=yes']
    env = dict(PYTHONPATH=str(ROOT / 'src'), CUBLAS_WORKSPACE_CONFIG=':4096:8',
               OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2',
               HF_HUB_OFFLINE='1', XFORMERS_DISABLED='1')
    command = shlex.join(['env'] + [f'{k}={v}' for k, v in env.items()] + [str(PYTHON), '-u'] + args)
    jid = subprocess.check_output(cmd + ['--wrap', command], text=True).strip().split(';')[0]
    assert jid.isdigit()
    print('SUBMITTED', name, jid, flush=True)
    return jid


def main():
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['w1', 'prepare', 'launch', 'task', 'report', 'promote'])
    p.add_argument('--kind', choices=['w1', 'factorial'])
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'jobs.json'
    if a.stage == 'task':
        import os
        jobs = json.loads(path.read_text())
        task = jobs[a.kind + '_tasks'][int(os.environ['SLURM_ARRAY_TASK_ID'])]
        module = 'cvgte.w1_extra_seeds' if a.kind == 'w1' else 'cvgte.factorial_train'
        args = [str(PYTHON), '-u', '-m', module, 'task', '--fold', task['fold'], '--seed', str(task['seed'])]
        if a.kind == 'factorial':
            args += ['--variant', task['variant']]
        subprocess.run(args, check=True)
        return
    if a.stage == 'report':
        subprocess.run([str(PYTHON), '-m', 'cvgte.factorial_train', 'aggregate'], check=True)
        subprocess.run([str(PYTHON), '-m', 'cvgte.w1_extra_seeds', 'aggregate'], check=True)
        return
    if a.stage == 'promote':
        jobs = json.loads(path.read_text())
        subprocess.run(['scontrol', 'update', 'JobId=' + jobs['factorial_array'], 'ArrayTaskThrottle=2'], check=True)
        return
    with (OUT / 'launcher.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        jobs = json.loads(path.read_text()) if path.exists() else dict(formal_runs=76, concurrency_limit=2)
        if a.stage == 'w1':
            jobs['w1_tasks'] = [dict(fold=f, seed=s) for s in [43, 44, 45] for f in FOLDS]
            save(path, jobs)
            if 'w1_preflight' not in jobs:
                from cvgte.w1_extra_seeds import prepare
                prepare()
                jobs['w1_preflight'] = submit('MVGT_W1_check', ['-m', 'cvgte.w1_extra_seeds', 'preflight'], gpu=True, hours=2)
                save(path, jobs)
            if 'w1_array' not in jobs:
                jobs['w1_array'] = submit('MVGT_W1_seeds', [str(Path(__file__).resolve()), 'task', '--kind', 'w1'],
                                           'afterok:' + jobs['w1_preflight'], gpu=True, array='0-11%1')
                save(path, jobs)
            if 'w1_report' not in jobs:
                jobs['w1_report'] = submit('MVGT_W1_report', ['-m', 'cvgte.w1_extra_seeds', 'aggregate'],
                                            'afterok:' + jobs['w1_array'], hours=2)
                save(path, jobs)
        elif a.stage == 'prepare':
            from cvgte.factorial_inputs import freeze
            freeze()
            if 'prepare' not in jobs:
                jobs['prepare'] = submit('MVGT_F_prepare', ['-m', 'cvgte.factorial_inputs', 'prepare'], gpu=True)
                save(path, jobs)
            if 'preflight' not in jobs:
                jobs['preflight'] = submit('MVGT_F_check', ['-m', 'cvgte.factorial_train', 'preflight'],
                                           'afterok:' + jobs['prepare'], gpu=True, hours=3)
                save(path, jobs)
        else:
            assert 'preflight' in jobs and 'w1_array' in jobs
            jobs['factorial_tasks'] = [dict(variant=f'F{i:02}', fold=f, seed=s)
                                       for s in [42, 43] for i in range(1, 9) for f in FOLDS]
            save(path, jobs)
            if 'factorial_array' not in jobs:
                # W1 and the factorial pipeline each use one GPU. Promote the
                # factorial array to two only after the W1 array has finished.
                dependency = 'afterok:' + jobs['preflight']
                jobs['factorial_array'] = submit('MVGT_F_train', [str(Path(__file__).resolve()), 'task', '--kind', 'factorial'],
                                                 dependency, gpu=True, array='0-63%1')
                save(path, jobs)
            if 'promote' not in jobs:
                jobs['promote'] = submit('MVGT_F_two_gpu', [str(Path(__file__).resolve()), 'promote'],
                                         'afterok:' + jobs['preflight'] + ',afterany:' + jobs['w1_array'], hours=1)
                save(path, jobs)
            if 'factorial_report' not in jobs:
                jobs['factorial_report'] = submit('MVGT_F_report', ['-m', 'cvgte.factorial_train', 'aggregate'],
                                                  'afterok:' + jobs['factorial_array'], hours=3)
                save(path, jobs)
        print(json.dumps(jobs, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
