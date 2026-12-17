"""Restore the cancelled DAG using only real dependencies on gpu03/gpu07."""
import fcntl
import getpass
import json
import re
import shlex
import shutil
import subprocess
from pathlib import Path

ROOT = Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project')
OUT = ROOT / 'outputs/selfmvgte_teacher_repair_v1'
REGISTRY = ROOT / 'outputs/two_gpu_scheduler_v1'
ALLOWED = {'gpu03', 'gpu07'}


def atomic(path, data):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


def account_audit():
    ids = subprocess.check_output(['squeue', '-r', '-h', '-u', getpass.getuser(), '-o', '%i'], text=True).split()
    result = []
    for jid in ids:
        text = subprocess.check_output(['scontrol', 'show', 'job', jid, '-o'], text=True)
        data = dict(re.findall(r'(\w+)=(\S+)', text))
        scope = data.get('ReqNodeList', '(null)')
        assert scope != '(null)', (jid, data)
        nodes = subprocess.check_output(['scontrol', 'show', 'hostnames', scope], text=True).split()
        assert set(nodes) <= ALLOWED, (jid, nodes)
        result.append(dict(id=jid, name=data['JobName'], state=data['JobState'],
            nodes=nodes, allocation=data.get('AllocTRES'), dependency=data.get('Dependency')))
    return result


def main():
    verification = json.loads((OUT / 'verification.json').read_text())
    assert verification['status'] == 'passed'
    logs = OUT / 'logs'
    logs.mkdir(exist_ok=True)
    with (REGISTRY / 'scheduler.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        before = account_audit()
        atomic(OUT / 'account_before_submission.json', before)
        path = OUT / 'jobs.json'
        jobs = json.loads(path.read_text()) if path.exists() else {}

        def submit(key, module, args, deps=(), node='gpu07', gpu=True, hours=24, mem='48G'):
            if key in jobs:
                return jobs[key]['id']
            # Every dependency below is a preceding checkpoint, generated input,
            # preflight, or report input; no global lane/batch barriers.
            command = ['env', 'PYTHONPATH=' + str(ROOT / 'src'), 'OMP_NUM_THREADS=2',
                'MKL_NUM_THREADS=2', 'OPENBLAS_NUM_THREADS=2', 'XFORMERS_DISABLED=1',
                'HF_HUB_OFFLINE=1', 'CUBLAS_WORKSPACE_CONFIG=:4096:8',
                str(ROOT / 'envs/selfmvgte/bin/python'), '-u', '-m', module] + list(args)
            cmd = ['sbatch', '--parsable', '--partition=gpu', '--nodes=1', '--ntasks=1',
                '--nodelist=' + node, '--cpus-per-task=4', '--mem=' + mem,
                f'--time={hours}:00:00', '--job-name=SPR_' + key,
                '--chdir=' + str(ROOT / 'src'), '--output=' + str(logs / (key + '_%j.log'))]
            if gpu:
                cmd.append('--gres=gpu:rtx_5090:1')
            if deps:
                cmd += ['--dependency=' + ','.join(deps), '--kill-on-invalid-dep=yes']
            jid = subprocess.check_output(cmd + ['--wrap', shlex.join(command)], text=True).strip().split(';')[0]
            jobs[key] = dict(id=jid, node=node, gpus=int(gpu), dependencies=list(deps), command=command)
            atomic(path, jobs)
            print('REPAIR_SUBMITTED', key, jid, node, list(deps), flush=True)
            return jid

        repair = 'experiments.selfmvgte_teacher_repair_v1.repair'
        run = 'experiments.selfmvgte_paper_v2.run'
        previous = None
        for phase, count in [('gf', 15), ('mixed', 8)]:
            for epoch in range(1, count + 1):
                deps = ['afterok:' + previous] if previous else []
                previous = submit(f'teacher_{phase}_{epoch:02d}', repair,
                    ['train', '--phase', phase, '--epoch', str(epoch)], deps)
        inferred = submit('teacher_infer', repair, ['infer'], ['afterok:' + previous], hours=3, mem='32G')
        checked = submit('check_token', run, ['preflight', '--teacher', 'gat_token'],
                         ['afterok:' + inferred], hours=1, mem='32G')
        downstream = []
        for variant in ['P03', 'P04']:
            for seed, node in [(42, 'gpu03'), (43, 'gpu07')]:
                downstream.append(submit(f'{variant}_s{seed}', run,
                    ['task', '--variant', variant, '--seed', str(seed)],
                    ['afterok:' + checked], node=node, hours=12, mem='32G'))
        # Existing P01/P02 and reporting jobs keep running; their completion is a
        # genuine input dependency and prevents competing writes to report files.
        baseline = [entry['id'] for entry in before if entry['name'] in
                    ['SP_P01_s42', 'SP_P01_s43', 'SP_P02_s42', 'SP_P02_s43',
                     'SP_report_original', 'SP_report_all']]
        submit('report_all', run, ['aggregate'], ['afterany:' + ':'.join(downstream + baseline)],
               node='gpu03', gpu=False, hours=1, mem='8G')
        registry_path = REGISTRY / 'registry.json'
        registry = json.loads(registry_path.read_text())
        backup = OUT / 'scheduler_registry_before_repair.json'
        if not backup.exists():
            shutil.copy2(registry_path, backup)
        registry.update(global_gpu_limit=16, allowed_nodes=sorted(ALLOWED))
        registry.setdefault('batches', {})[str(OUT)] = dict(tasks=jobs,
            global_gpu_limit=16, allowed_nodes=sorted(ALLOWED),
            policy='Only computational dependencies; no artificial GPU lane cap')
        atomic(registry_path, registry)
        atomic(OUT / 'account_after_submission.json', account_audit())


if __name__ == '__main__':
    main()
