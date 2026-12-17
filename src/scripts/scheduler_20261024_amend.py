"""One recorded, fail-closed scheduler migration for the authorized 2026-10-24 changes."""
import datetime
import fcntl
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess

ROOT = Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project')
OUT = ROOT / 'outputs'
DEST = OUT / 'scheduler_20261024_split_loso_cancel_p04'
REG = OUT / 'two_gpu_scheduler_v1'
ADAPTER = ROOT / 'src/scripts/scheduler_20261024_runtime.py'
PYTHON = ROOT / 'envs/selfmvgte/bin/python'
ALLOWED = {'gpu03', 'gpu07'}


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2) + '\n')
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text())


def call(argv):
    proc = subprocess.run([str(x) for x in argv], text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode:
        raise RuntimeError(dict(command=argv, returncode=proc.returncode, stdout=proc.stdout, stderr=proc.stderr))
    return proc.stdout.strip()


def job(jid):
    text = call(['scontrol', 'show', 'job', '-dd', jid])
    # Limit to metadata before SubmitLine so command arguments cannot shadow fields.
    meta = dict(re.findall(r'\b(\w+)=([^\s]+)', text.split('SubmitLine=')[0]))
    idx = re.search(r'IDX:([^)]*)', text)
    state = meta['JobState']
    return dict(id=jid, name=meta['JobName'], state=state, reason=meta['Reason'],
                requested_node=meta.get('ReqNodeList'), node=meta.get('NodeList') if state == 'RUNNING' else None,
                physical_gpu_idx=idx[1] if idx else None,
                actual_start_server_utc8=meta.get('StartTime') if state == 'RUNNING' else None,
                dependency=meta.get('Dependency'), raw=text)


def audit():
    ids = call(['squeue', '-r', '-h', '-u', 'hanyt22', '-o', '%i']).split()
    jobs = [job(jid) for jid in ids]
    for j in jobs:
        assert j['requested_node'] not in [None, '(null)'], j
        assert set(call(['scontrol', 'show', 'hostnames', j['requested_node']]).split()) <= ALLOWED, j
    return dict(checked_utc=now(), jobs=jobs,
                nodes={n: call(['scontrol', 'show', 'node', n]) for n in sorted(ALLOWED)})


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    with (REG / 'scheduler.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        resuming = (DEST / 'started.json').exists()
        before = read(DEST / 'account_before.json') if resuming else audit()
        if not resuming:
            atomic(DEST / 'account_before.json', before)
            for jid in ['9982', '9983', '9631', '9632', '9633', '9634', '9635', '9636']:
                assert job(jid)['state'] == 'PENDING', (jid, job(jid)['state'])
        paths = [REG / 'registry.json', OUT / 'selfmvgte_teacher_repair_v1/jobs.json',
                 OUT / 'gaze_noise400_loso_v1/jobs.json', OUT / 'egobody_gaze400_v1/training_jobs.json',
                 OUT / 'egobody_gaze400_v1/launch_complete.json', OUT / 'egobody_gaze400_v1/submission_status.json']
        for path in paths:
            target = DEST / 'before' / path.relative_to(OUT)
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists(): shutil.copy2(path, target)
        report = OUT / 'selfmvgte_paper_v2/report'
        if report.exists() and not (DEST / 'before/paper_report').exists():
            shutil.copytree(report, DEST / 'before/paper_report')
        for filename in ['preflight_gat_token.json']:
            p = OUT / 'selfmvgte_paper_v2' / filename
            if p.exists() and not (DEST / ('before/' + filename)).exists():
                shutil.copy2(p, DEST / ('before/' + filename))
        (DEST / 'logs').mkdir(exist_ok=True)
        journal = read(DEST / 'journal.json') if resuming else dict(started_utc=now(), changes=[], submissions=[], status='in_progress')
        assert journal['status'] == 'in_progress', 'Migration already completed'
        if not resuming: atomic(DEST / 'started.json', journal)

        def record(change):
            journal['changes'].append(dict(at_utc=now(), **change))
            atomic(DEST / 'journal.json', journal)

        def mutate(args):
            if any(c.get('command') == args for c in journal['changes']):
                return
            result = call(args)
            record(dict(command=args, output=result))

        env = ['env', 'PYTHONPATH=' + str(ROOT / 'src'), 'OMP_NUM_THREADS=2', 'MKL_NUM_THREADS=2',
               'OPENBLAS_NUM_THREADS=2', 'HF_HUB_OFFLINE=1', 'XFORMERS_DISABLED=1', 'CUBLAS_WORKSPACE_CONFIG=:4096:8']

        def submit(name, node, stage, gpu, deps=None, extra=(), mem='32G', hours=12):
            existing = [s for s in journal['submissions'] if s['name'] == name]
            if existing:
                assert len(existing) == 1
                return existing[0]
            cmd = env + [str(PYTHON), '-u', str(ADAPTER), stage] + list(extra)
            if gpu:
                cmd = ['srun', '--ntasks=1', '--gpus-per-task=rtx_5090:1', '--gpu-bind=single:1'] + cmd
            flags = ['sbatch', '--parsable', '--hold', '--partition=gpu', '--nodes=1', '--ntasks=1',
                     '--nodelist=' + node, '--cpus-per-task=' + ('4' if gpu else '2'), '--mem=' + mem,
                     f'--time={hours}:00:00', '--job-name=' + name, '--chdir=' + str(ROOT / 'src'),
                     '--output=' + str(DEST / 'logs' / (name + '_%j.log')), '--kill-on-invalid-dep=yes']
            if gpu: flags += ['--gres=gpu:rtx_5090:1', '--gpus-per-task=rtx_5090:1']
            if deps: flags.append('--dependency=' + deps)
            jid = call(flags + ['--wrap', shlex.join(cmd)]).split(';')[0]
            assert jid.isdigit()
            item = dict(id=jid, name=name, node=node, gpus=int(gpu), dependencies=[deps] if deps else [],
                        command=cmd, submitted_utc=now())
            journal['submissions'].append(item)
            record(dict(submitted=item))
            print('SUBMITTED_HELD', json.dumps(item), flush=True)
            return item

        # Stop legacy pending launchers during the dependency transition.
        mutate(['scontrol', 'hold', '9982,9983,9631,9636'])
        # Throttle preparation only, never GPU training concurrency.
        for array in ['9876', '9877']:
            mutate(['scontrol', 'update', 'JobId=' + array, 'ArrayTaskThrottle=16'])

        check = submit('SPR_check_P03', 'gpu07', 'paper-check', True, 'afterok:9630', hours=1)
        report = submit('SPR_report_P01_P03', 'gpu03', 'paper-report', False, 'afterany:9632:9633', mem='8G', hours=1)
        mutate(['scontrol', 'update', 'JobId=9632', 'Dependency=afterok:' + check['id']])
        mutate(['scontrol', 'update', 'JobId=9633', 'Dependency=afterok:' + check['id']])
        for jid in ['9634', '9635', '9631', '9636']:
            mutate(['scancel', jid])

        # gpu07 already hosts the teacher. Pack its currently free GPU slots first.
        node = call(['scontrol', 'show', 'node', 'gpu07'])
        alloc = re.search(r'AllocTRES=([^\s]+)', node)[1]
        allocated_gpu = re.search(r'(?:^|,)gres/gpu=(\d+)', alloc)
        free07 = max(0, 8 - (int(allocated_gpu[1]) if allocated_gpu else 0))
        prepare = read(OUT / 'gaze_noise400_loso_v1/jobs.json')['prepare']
        tasks = []
        for index, (fold, seed) in enumerate((f, s) for f in ['Commons', 'Kitchen', 'Lab', 'Shop'] for s in [42, 43]):
            # Completed preparation jobs have aged out of slurmctld. Their frozen
            # prepared/CPU-check artifacts are the persisted completion gate.
            base = OUT / 'gaze_noise400_loso_v1' / fold
            import hashlib
            for filename in ['prepared.json', 'cpu_check.json']:
                ready = read(base / filename)
                assert ready['status'] in ['complete', 'passed']
                assert ready['protocol_sha256'] == hashlib.sha256((base / 'protocol.json').read_bytes()).hexdigest()
            item = submit(f'LN400_{fold}_s{seed}', 'gpu07' if index < free07 else 'gpu03', 'loso', True,
                          None, ['--index', str(index)])
            item.update(logical_experiment_index=index, fold=fold, seed=seed,
                        fulfilled_prepare_job=prepare[fold], input_gate='Frozen prepared.json + cpu_check.json; runtime hash validation')
            tasks.append(item)
        mutate(['scontrol', 'update', 'JobId=9983', 'Dependency=afterok:' + ':'.join(t['id'] for t in tasks)])
        mutate(['scancel', '9982'])

        # Requeue the least advanced 16 shards under their original array IDs.
        # Existing completed .npz + .json caches are verified and skipped on restart.
        running = []
        for j in before['jobs']:
            if j['id'].startswith('9877_') and j['state'] == 'RUNNING':
                index = int(j['id'].split('_')[1])
                path = OUT / 'egobody_gaze400_v1/candidate_shards' / f'progress_{index:03}.json'
                progress = read(path) if path.exists() else dict(done=0, total=1)
                running.append((progress['done'] / progress['total'], j['id'], progress))
        selected = sorted(running)[:max(0, len(running) - 16)]
        atomic(DEST / 'requeued_cpu_shards.json', [dict(id=j, progress=p) for _, j, p in selected])
        if selected:
            mutate(['scontrol', 'requeue', ','.join(j for _, j, _ in selected)])

        # Update mutable bookkeeping; originals and all scientific protocols remain intact.
        repair_path = OUT / 'selfmvgte_teacher_repair_v1/jobs.json'
        repair = read(repair_path)
        for key in ['P04_s42', 'P04_s43']:
            repair[key].update(status='cancelled_by_user', cancelled_utc=now(), active=False)
        for key, value in [('check_token', check), ('report_all', report)]:
            value['supersedes'] = repair[key]['id']
            repair[key] = value
        for key in ['P03_s42', 'P03_s43']:
            repair[key]['dependencies'] = ['afterok:' + check['id']]
        atomic(repair_path, repair)
        loso_path = OUT / 'gaze_noise400_loso_v1/jobs.json'
        loso = read(loso_path)
        loso['batch'].update(status='cancelled_superseded', active=False, replaced_by=[t['id'] for t in tasks])
        loso['tasks'] = tasks
        loso['report']['dependencies'] = ['afterok:' + ':'.join(t['id'] for t in tasks)]
        loso['packing'] = 'Independent one-GPU tasks; pack free gpu07 slots then gpu03; no whole-node barrier'
        loso['scheduler_amendment'] = str(DEST)
        atomic(loso_path, loso)
        egopath = OUT / 'egobody_gaze400_v1/training_jobs.json'
        ego = read(egopath)
        for key in ['candidates03', 'candidates07']:
            ego[key].update(array_task_throttle=16, scheduler_amendment=str(DEST))
        atomic(egopath, ego)
        launch = read(OUT / 'egobody_gaze400_v1/launch_complete.json')
        import hashlib
        launch.update(original_jobs_sha256=launch['jobs_sha256'],
                      jobs_sha256=hashlib.sha256(egopath.read_bytes()).hexdigest(), scheduler_amendment=str(DEST))
        atomic(OUT / 'egobody_gaze400_v1/launch_complete.json', launch)
        registry = read(REG / 'registry.json')
        registry.update(global_gpu_limit=16, allowed_nodes=sorted(ALLOWED),
                        latest_dependency_amendment=str(DEST),
                        scheduling_policy='Pack adjacent available GPUs when Slurm permits; no all-eight allocation barrier; CPU prep <=64 reserved CPUs/node; true data/checkpoint dependencies only')
        registry['batches'][str(OUT / 'selfmvgte_teacher_repair_v1')]['tasks'] = repair
        registry['batches'][str(OUT / 'gaze_noise400_loso_v1')] = loso
        registry['batches'][str(OUT / 'egobody_gaze400_v1')] = dict(tasks=ego, scheduler_amendment=str(DEST))
        atomic(REG / 'registry.json', registry)
        for item in tasks + [check, report]:
            mutate(['scontrol', 'release', item['id']])
        mutate(['scontrol', 'release', '9983'])
        after = audit()
        atomic(DEST / 'account_after.json', after)
        obsolete = {'9982', '9631', '9634', '9635', '9636'}
        for j in after['jobs']:
            refs = set(re.findall(r':(\d+)', j['dependency'] or ''))
            assert not refs & obsolete, (j['id'], j['dependency'])
            assert j['reason'] not in ['DependencyNeverSatisfied', 'JobHeldUser'], j
        journal.update(status='applied', completed_utc=now(), preserved_dependencies=[
            'Teacher epoch checkpoint chain -> inference -> P03-only preflight -> two P03 models',
            'EgoBody both candidate arrays -> merge -> GPU check -> 24 independent models -> report',
            'Per-fold completed inputs and GPU preflight -> independent LOSO model -> complete eight-run report'])
        atomic(DEST / 'journal.json', journal)
        print('AMENDMENT_APPLIED', str(DEST), flush=True)
        for item in journal['submissions']:
            current = job(item['id'])
            current.pop('raw')
            print('STATUS', json.dumps(current), flush=True)


if __name__ == '__main__':
    main()
