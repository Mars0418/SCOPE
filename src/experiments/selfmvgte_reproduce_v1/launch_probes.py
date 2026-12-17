"""Launch four source-training recipe probes without modifying P experiments."""
import fcntl
import json
import re
import shlex
import shutil
import subprocess
from .launch_diagnostics import ROOT, REGISTRY, account, atomic

OUT = ROOT / 'outputs/selfmvgte_reproduce_v1/source_probes'


def main():
    (OUT / 'logs').mkdir(parents=True, exist_ok=True)
    with (REGISTRY / 'scheduler.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        before = account()
        atomic(OUT / 'account_before.json', before)
        assert all(set(j['request']) <= {'gpu03', 'gpu07'} and j['request'] for j in before['jobs'] if j['state'] == 'PENDING')
        n = before['nodes']['gpu07']
        a = re.search(r'AllocTRES=([^\n]*)', n).group(1)
        g = re.search(r'(?:^|,)gres/gpu=(\d+)', a)
        assert (int(g.group(1)) if g else 0) <= 4
        assert int(re.search(r'CPUAlloc=(\d+)', n).group(1)) <= 112
        assert int(re.search(r'AllocMem=(\d+)', n).group(1)) + 4*49152 < int(re.search(r'RealMemory=(\d+)', n).group(1))
        path = OUT / 'jobs.json'
        jobs = json.loads(path.read_text()) if path.exists() else {}
        for key in ['T00', 'T01', 'T02', 'T03']:
            if key in jobs:
                continue
            command = ['env', 'PYTHONPATH=' + str(ROOT/'src'), 'OMP_NUM_THREADS=2', 'MKL_NUM_THREADS=2',
                'OPENBLAS_NUM_THREADS=2', 'XFORMERS_DISABLED=1', 'HF_HUB_OFFLINE=1',
                str(ROOT/'envs/selfmvgte/bin/python'), '-u', '-m', 'experiments.selfmvgte_reproduce_v1.source_probe',
                'run', '--variant', key, '--epochs', '1']
            cmd = ['sbatch', '--parsable', '--partition=gpu', '--nodes=1', '--ntasks=1', '--nodelist=gpu07',
                '--cpus-per-task=4', '--mem=48G', '--gres=gpu:rtx_5090:1', '--time=03:00:00',
                '--job-name=SRT_' + key, '--chdir=' + str(ROOT/'src'),
                '--output=' + str(OUT/'logs'/(key+'_%j.log')), '--wrap', shlex.join(command)]
            jid = subprocess.check_output(cmd, text=True).strip().split(';')[0]
            jobs[key] = dict(id=jid, node='gpu07', gpus=1, dependencies=[], command=command,
                scope='source-only one-epoch recipe probe; in-process preflight required before training')
            atomic(path, jobs)
            print('PROBE_SUBMITTED', key, jid, flush=True)
        rp = REGISTRY / 'registry.json'
        registry = json.loads(rp.read_text())
        if not (OUT/'registry_before.json').exists():
            shutil.copy2(rp, OUT/'registry_before.json')
        registry.setdefault('batches', {})[str(OUT)] = dict(tasks=jobs, allowed_nodes=['gpu03','gpu07'], global_gpu_limit=16)
        atomic(rp, registry)
        atomic(OUT/'account_after.json', account())


if __name__ == '__main__':
    main()
