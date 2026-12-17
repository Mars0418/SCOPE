"""Recorded runtime amendment: exclude seminar_h52; reuse frozen inputs read-only."""
from __future__ import annotations
import argparse
import collections
import copy
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys

ROOT = Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project')
OLD = ROOT / 'outputs/egobody_gaze400_v1'
OUT = ROOT / 'outputs/egobody_gaze400_noh52_v1'
SCRIPT = ROOT / 'src/scripts/egobody_drop_h52_20261025.py'
PYTHON = ROOT / 'envs/selfmvgte/bin/python'
EXCLUDED = 'seminar_h52'

def read(p):
    return json.loads(Path(p).read_text())

def rows(p):
    with Path(p).open() as f:
        return [json.loads(x) for x in f]

def digest(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

def save(p, value):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_name(p.name + f'.{os.getpid()}.tmp')
    t.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    t.replace(p)

def jsonl(p, values):
    with Path(p).open('w') as f:
        for v in values:
            f.write(json.dumps(v, ensure_ascii=False, allow_nan=False) + '\n')

def parent_verify():
    from experiments.egobody_gaze400_v1.protocol import verify_training
    return verify_training()

def verify():
    parent_verify()
    p = read(OUT / 'protocol.json')
    assert p['adapter_sha256'] == digest(SCRIPT), 'amendment adapter changed'
    assert p['parent_protocol_sha256'] == digest(OLD / 'protocol.json')
    for name, h in p['files'].items():
        assert digest(OUT / name) == h, 'amended metadata changed: ' + name
    for name, h in p['parent_completion_files'].items():
        assert digest(OLD / name) == h, 'parent completion changed: ' + name
    assert EXCLUDED not in p['policy']['folds'] and p['policy']['formal_runs'] == 22
    return p

def prepare():
    if (OUT / 'protocol.json').exists():
        verify()
        print('PREPARED_ALREADY', read(OUT / 'prepared.json')['counts'], flush=True)
        return
    parent = parent_verify()
    source = rows(OLD / 'inputs.jsonl')
    raw = {x['sample_id']: x for x in rows(OLD / 'raw_audit.jsonl')}
    raw_done = read(OLD / 'raw_prepared.json')
    assert raw_done['status'] == 'complete' and raw_done['audit_sha256'] == digest(OLD / 'raw_audit.jsonl')
    removed = [x for x in source if x['room'] == EXCLUDED]
    assert len(removed) == 3546 and all(raw[x['sample_id']]['status'] != 'ready' for x in removed)
    retained = [i for i, x in enumerate(source) if x['room'] != EXCLUDED]
    data = [source[i] for i in retained]
    assert len(data) == 51213
    labels = {x['sample_id']: x for x in rows(OLD / 'labels.jsonl')}
    candidates = {}
    completion_files = {'raw_prepared.json': digest(OLD / 'raw_prepared.json'),
                        'raw_audit.jsonl': digest(OLD / 'raw_audit.jsonl')}
    for shard in range(64):
        name = f'candidate_shards/complete_{shard:03}.json'
        done = read(OLD / name)
        assert done['status'] == 'complete'
        audit_name = f'candidate_shards/audit_{shard:03}.jsonl'
        records = rows(OLD / audit_name)
        assert len(records) == done['samples']
        for a in records:
            assert a['sample_id'] not in candidates
            candidates[a['sample_id']] = a
        completion_files[name] = digest(OLD / name)
        completion_files[audit_name] = digest(OLD / audit_name)
    assert len(candidates) == len(source)
    policy = copy.deepcopy(parent['policy'])
    cache_order = list(policy['folds'])
    policy.update(version='egobody-gaze400-noh52-v1', formal_runs=22,
                  folds=[f for f in cache_order if f != EXCLUDED],
                  excluded_rooms=[EXCLUDED],
                  mixed='Original seed42 80/10/10 assignments, then remove seminar_h52; no reshuffle',
                  loso='Original held-room assignments, then remove seminar_h52 from every split; ten held-room tests',
                  amendment='User explicitly excluded seminar_h52 on 2026-10-25; original frozen experiment preserved')
    original_splits = read(OLD / 'splits.json')
    assign = {f: [original_splits['assignment'][f][i] for i in retained] for f in policy['folds']}
    counts = {f: dict(collections.Counter(v)) for f, v in assign.items()}
    r0 = read(OLD / 'r0.json')
    import numpy as np
    for f in policy['folds']:
        norms = [n for x, s in zip(data, assign[f]) if s == 'train' and raw[x['sample_id']]['status'] == 'ready'
                 for n in raw[x['sample_id']]['raw_norms']]
        assert r0[f]['r0'] == float(np.median(norms)) and r0[f]['training_views'] == len(norms)
        if f != 'mixed':
            assert all((s == 'test') == (x['room'] == f) for x, s in zip(data, assign[f]))
    OUT.mkdir(parents=True, exist_ok=True)
    jsonl(OUT / 'inputs.jsonl', data)
    jsonl(OUT / 'labels.jsonl', [labels[x['sample_id']] for x in data])
    jsonl(OUT / 'raw_audit.jsonl', [raw[x['sample_id']] for x in data])
    jsonl(OUT / 'candidate_audit.jsonl', [candidates[x['sample_id']] for x in data])
    save(OUT / 'splits.json', dict(assignment=assign, counts=counts, grouping='room', split_seed=42,
                                 input_sha256=digest(OUT / 'inputs.jsonl')))
    save(OUT / 'r0.json', {f: r0[f] for f in policy['folds']})
    supported = {f: {s: dict(total=0, usable=0) for s in ['train', 'val', 'test']} for f in policy['folds']}
    for i, x in enumerate(data):
        a = candidates[x['sample_id']]
        if a['status'] == 'ready':
            assert [v['fold'] for v in a['folds']] == cache_order
        for f in policy['folds']:
            c = supported[f][assign[f][i]]
            c['total'] += 1
            c['usable'] += int(a['status'] == 'ready' and a['folds'][cache_order.index(f)]['supported'] > 0)
    assert all(v['usable'] > 0 for ss in supported.values() for v in ss.values())
    save(OUT / 'split_audit.json', dict(status='passed', counts=counts, excluded_room=EXCLUDED,
        excluded_samples=len(removed), retained_samples=len(data), assignment_sha256=digest(OUT / 'splits.json'),
        all_retained_assignments_unchanged=True, all_train_r0_values_and_view_counts_unchanged=True,
        cached_fold_order=cache_order, per_fold_input_counts=supported))
    names = ['inputs.jsonl', 'labels.jsonl', 'raw_audit.jsonl', 'candidate_audit.jsonl',
             'splits.json', 'r0.json', 'split_audit.json']
    protocol = dict(policy=policy, cached_fold_order=cache_order, parent_protocol_sha256=digest(OLD / 'protocol.json'),
        adapter_sha256=digest(SCRIPT), parent_completion_files=completion_files,
        files={n: digest(OUT / n) for n in names}, created_utc=now())
    save(OUT / 'protocol.json', protocol)
    shutil.copy2(SCRIPT, OUT / SCRIPT.name)
    save(OUT / 'prepared.json', dict(status='complete', counts=supported, protocol_sha256=digest(OUT / 'protocol.json'),
        candidate_audit_sha256=digest(OUT / 'candidate_audit.jsonl'), cache_reused_read_only=True, completed_utc=now()))
    verify()
    print('PREPARED', json.dumps(supported), flush=True)

def configure():
    p = verify()
    from experiments.egobody_gaze400_v1 import inputs as inp, run, checks
    for name in ['manifest', 'policy', 'splits', 'target_table', 'audit', 'load_sample']:
        getattr(inp, name).cache_clear()
    for module in [inp, run, checks]:
        module.OUT = OUT
        module.verify_training = verify
    # The shared NPZ files retain the original twelve-fold slot order, including the
    # excluded room. Reindexing by the shorter policy would silently use wrong slots.
    original_init = inp.Dataset.__init__
    def init(self, rows_, fold, labels=True):
        original_init(self, rows_, fold, labels)
        self.fi = p['cached_fold_order'].index(fold)
    inp.Dataset.__init__ = init
    return inp, run, checks

def cpu_check():
    import torch
    torch.set_num_threads(2)
    p = verify()
    from experiments.egobody_gaze400_v1 import inputs as original
    source = {x['sample_id']: x for x in original.manifest()}
    audit = rows(OUT / 'raw_audit.jsonl')
    pick = [next(a for a in audit if a['status'] == 'ready' and len(a['present_cameras']) == n) for n in [3, 5]]
    selected = [source[a['sample_id']] for a in pick]
    reference = {}
    for f in p['policy']['folds']:
        reference[f] = original.Dataset(selected, f).batch([0, 1], 'cpu')
    inp, run, checks = configure()
    for f in p['policy']['folds']:
        x, y, sid = inp.Dataset(selected, f).batch([0, 1], 'cpu')
        xx, yy, oldsid = reference[f]
        assert sid == oldsid
        for k in x:
            torch.testing.assert_close(x[k], xx[k], rtol=0, atol=0)
        for k in y:
            torch.testing.assert_close(y[k], yy[k], rtol=0, atol=0)
    result = checks.check_batch(inp.Dataset(selected, 'mixed'), [0, 1], 'cpu')
    save(OUT / 'cpu_check.json', dict(status='passed', checks=result,
        all_11_fold_batches_bitwise_equal_to_parent=True, includes_three_and_five_views=True,
        protocol_sha256=digest(OUT / 'protocol.json'), checked_utc=now()))
    print('CPU_CHECK_PASSED', flush=True)

def account_audit():
    env = dict(os.environ, TZ='America/New_York')
    commands = dict(queue=['squeue', '-u', os.environ.get('USER', 'hanyt22'), '-o', '%i|%j|%T|%N|%R|%b'],
        node_jobs=['squeue', '-w', 'gpu03,gpu07', '-o', '%i|%j|%u|%T|%C|%m|%b|%R'],
        gpu03=['scontrol', 'show', 'node', 'gpu03'], gpu07=['scontrol', 'show', 'node', 'gpu07'],
        allocations=['scontrol', 'show', 'jobs', '-d'])
    return dict(checked_utc=now(), **{k: subprocess.check_output(v, text=True, env=env) for k, v in commands.items()})

def submit_job(name, stage, node='gpu07', gpu=False, deps=None, extra=None, memory='8G', limit='01:00:00'):
    command = shlex.join(['env', 'PYTHONPATH=' + str(ROOT / 'src'), 'OMP_NUM_THREADS=2', 'MKL_NUM_THREADS=2',
        'OPENBLAS_NUM_THREADS=2', 'HF_HUB_OFFLINE=1', 'XFORMERS_DISABLED=1', 'CUBLAS_WORKSPACE_CONFIG=:4096:8',
        str(PYTHON), '-u', str(SCRIPT), stage] + (extra or []))
    flags = ['sbatch', '--parsable', '--partition=gpu', '--nodes=1', '--ntasks=1',
        '--cpus-per-task=2', '--mem=' + memory, '--time=' + limit, '--job-name=' + name,
        '--chdir=' + str(ROOT / 'src'), '--output=' + str(OUT / 'logs' / (name + '_%j.log')),
        '--kill-on-invalid-dep=yes']
    assert node in ['gpu03', 'gpu07', 'gpu03,gpu07']
    if ',' in node:
        nodes = set(subprocess.check_output(['sinfo', '-h', '-N', '-p', 'gpu', '-o', '%N'], text=True).split())
        assert {'gpu03', 'gpu07'} <= nodes
        excluded = sorted(nodes - {'gpu03', 'gpu07'})
        if excluded:
            flags += ['--exclude=' + ','.join(excluded)]
    else:
        flags += ['--nodelist=' + node]
    if gpu:
        flags += ['--gres=gpu:rtx_5090:1']
    if deps:
        flags += ['--dependency=' + deps]
    job = subprocess.check_output(flags + ['--wrap', command], text=True).strip().split(';')[0]
    return dict(id=job, name=name, requested_node=node, gpu_requested=int(gpu), dependencies=deps,
                command=command, submitted_utc=now())

def launch(stage):
    p = verify()
    (OUT / 'logs').mkdir(exist_ok=True)
    registry = OUT / 'training_jobs.json'
    jobs = read(registry) if registry.exists() else {}
    save(OUT / ('account_before_' + stage + '.json'), account_audit())
    def add(key, *args, **kw):
        if key not in jobs:
            jobs[key] = submit_job(*args, **kw)
            save(registry, jobs)
        return jobs[key]['id']
    if stage == 'submit-cpu':
        add('cpu_check', 'EG10_CPU_check', 'check-cpu', node='gpu03', memory='4G')
    else:
        assert read(OUT / 'cpu_check.json')['status'] == 'passed'
        pre = add('preflight', 'EG10_GPU_check', 'check-gpu', gpu=True, node='gpu03', memory='4G')
        training = []
        # No active account allocation remains at submission. Independent one-GPU
        # jobs can use either permitted node without requiring both simultaneously.
        for i, fold in enumerate(p['policy']['folds']):
            for seed in [42, 43]:
                training.append(add(f'{fold}_s{seed}', f'EG10_{i:02}_s{seed}', 'task', node='gpu03,gpu07',
                    gpu=True, deps='afterok:' + pre, extra=['--fold', fold, '--seed', str(seed)],
                    memory='16G', limit='2-20:00:00'))
        add('report', 'EG10_report', 'report', node='gpu03,gpu07', deps='afterany:' + ':'.join(training), memory='4G')
        save(OUT / 'launch_complete.json', dict(status='submitted', training_runs=22, jobs=jobs,
            protocol_sha256=digest(OUT / 'protocol.json'), replaces_cancelled_training_ids=list(range(9880, 9904)),
            data_dependencies_satisfied_by_verified_persistent_records=True, submitted_utc=now()))
    print(json.dumps(jobs), flush=True)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['prepare', 'check-cpu', 'check-gpu', 'task', 'report', 'submit-cpu', 'submit-training'])
    parser.add_argument('--fold')
    parser.add_argument('--seed', type=int)
    a = parser.parse_args()
    if a.stage == 'prepare':
        prepare()
    elif a.stage.startswith('submit-'):
        launch(a.stage)
    elif a.stage == 'check-cpu':
        cpu_check()
    else:
        import torch
        torch.set_num_threads(2)
        inp, run, checks = configure()
        if a.stage == 'check-gpu':
            assert read(OUT / 'cpu_check.json')['protocol_sha256'] == digest(OUT / 'protocol.json')
            checks.formal()
        elif a.stage == 'report':
            run.aggregate()
        else:
            assert a.fold in read(OUT / 'protocol.json')['policy']['folds'] and a.seed in [42, 43]
            sys.argv = [str(SCRIPT), 'task', '--fold', a.fold, '--seed', str(a.seed)]
            run.main()

if __name__ == '__main__':
    main()
