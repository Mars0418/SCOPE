"""Submit five independent diagnostic jobs under the current resource rules."""
import fcntl
import getpass
import json
import re
import shlex
import shutil
import subprocess
from datetime import datetime
from pathlib import Path
from .scheduler_node_scope import resolve_node_scope

ROOT = Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project')
OUT = ROOT / 'outputs/selfmvgte_reproduce_v1/teacher_diagnostics'
REGISTRY = ROOT / 'outputs/two_gpu_scheduler_v1'


def atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2))
    temp.replace(path)


def account():
    ids = subprocess.check_output(['squeue', '-r', '-h', '-u', getpass.getuser(), '-o', '%i'], text=True).split()
    jobs = []
    partitions = {}
    def expand(value):
        return subprocess.check_output(['scontrol', 'show', 'hostnames', value], text=True).split()
    def partition_nodes(name):
        if name not in partitions:
            raw = subprocess.check_output(['scontrol', 'show', 'partition', name], text=True)
            fields = dict(re.findall(r'(\w+)=(\S+)', raw))
            value = fields.get('Nodes')
            partitions[name] = dict(raw=raw, nodes=expand(value) if value not in [None, '(null)'] else [])
        return partitions[name]['nodes']
    for jid in ids:
        raw = subprocess.check_output(['scontrol', 'show', 'job', '-dd', jid], text=True)
        # Command text can contain strings resembling Slurm field names.
        # Only the scheduler's metadata header may define placement bounds.
        header = raw.split('\n   Command=', 1)[0].split('\n   SubmitLine=', 1)[0]
        d = dict(re.findall(r'(\w+)=(\S+)', header))
        scope = resolve_node_scope(d, expand, partition_nodes)
        jobs.append(dict(id=jid, name=d['JobName'], state=d['JobState'], **scope,
            node=d.get('NodeList'), allocation=d.get('AllocTRES'), dependency=d.get('Dependency'), raw=raw))
    nodes = {n: subprocess.check_output(['scontrol', 'show', 'node', n], text=True) for n in ['gpu03', 'gpu07']}
    return dict(time=datetime.now().astimezone().isoformat(), jobs=jobs, nodes=nodes,
                partition_scopes=partitions, request_semantics='conservative possible node set; explicit request retained separately')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'logs').mkdir(exist_ok=True)
    with (REGISTRY / 'scheduler.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        before = account()
        atomic(OUT / 'account_before.json', before)
        assert all(set(j['request']) <= {'gpu03', 'gpu07'} and j['request'] for j in before['jobs'] if j['state'] == 'PENDING'), 'pending account scope needs review'
        # Existing account work is concentrated on gpu07. These five single-GPU
        # jobs fit its eight GPUs and available CPU/memory at this audit.
        node = 'gpu07'
        text = before['nodes'][node]
        allocated = re.search(r'AllocTRES=([^\n]*)', text).group(1)
        g = re.search(r'(?:^|,)gres/gpu=(\d+)', allocated)
        assert (int(g.group(1)) if g else 0) == 0
        assert int(re.search(r'CPUAlloc=(\d+)', text).group(1)) <= 108
        specs = {f'{name}_{split}': ['source', '--dataset', name, '--split', split, '--count', '1024']
                 for name in ['gf', 'vat'] for split in ['train', 'test']}
        specs['mvgt'] = ['mvgt']
        path = OUT / 'jobs.json'
        jobs = json.loads(path.read_text()) if path.exists() else {}
        for key, args in specs.items():
            if key in jobs:
                continue
            command = ['env', 'PYTHONPATH=' + str(ROOT / 'src'), 'OMP_NUM_THREADS=2',
                'MKL_NUM_THREADS=2', 'OPENBLAS_NUM_THREADS=2', 'XFORMERS_DISABLED=1', 'HF_HUB_OFFLINE=1',
                str(ROOT / 'envs/selfmvgte/bin/python'), '-u', '-m',
                'experiments.selfmvgte_reproduce_v1.diagnose_teacher'] + args
            cmd = ['sbatch', '--parsable', '--partition=gpu', '--nodes=1', '--ntasks=1',
                '--nodelist=' + node, '--cpus-per-task=4', '--mem=32G', '--gres=gpu:rtx_5090:1',
                '--time=02:00:00', '--job-name=SRD_' + key, '--chdir=' + str(ROOT / 'src'),
                '--output=' + str(OUT / 'logs' / (key + '_%j.log')), '--wrap', shlex.join(command)]
            jid = subprocess.check_output(cmd, text=True).strip().split(';')[0]
            jobs[key] = dict(id=jid, node=node, gpus=1, dependencies=[], command=command)
            atomic(path, jobs)
            print('SUBMITTED', key, jid, node, flush=True)
        regpath = REGISTRY / 'registry.json'
        registry = json.loads(regpath.read_text())
        backup = OUT / 'registry_before.json'
        if not backup.exists():
            shutil.copy2(regpath, backup)
        registry.setdefault('batches', {})[str(OUT)] = dict(tasks=jobs, allowed_nodes=['gpu03', 'gpu07'], global_gpu_limit=16,
            policy='Independent single-GPU diagnostic jobs; no artificial dependencies')
        atomic(regpath, registry)
        atomic(OUT / 'account_after.json', account())


if __name__ == '__main__':
    main()
