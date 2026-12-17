"""Advance the authorized finite training DAG using source validation only.

Every continuation has a real Slurm dependency, durable hashes, an account
audit and a physical-allocation record. This never creates additional recipe
searches or changes settings in response to MVGT test results.
"""
import argparse
import fcntl
import json
import math
import re
import shlex
import shutil
import subprocess
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

from .launch_diagnostics import ROOT, REGISTRY, account, atomic
from experiments.selfmvgte_paper_v2.common import digest

BASE = ROOT / 'outputs/selfmvgte_reproduce_v1'
TEACHER = BASE / 'distributed_teacher_v1'
OUT = BASE / 'continuation_v2'
MAIN = BASE / 'gat_teacher_loso_v1'
MODES = ['paper_uniform', 'upstream_inout']
SELECTION_DATA = 'GF/VAT source validation only; no MVGT GT or source test'


def read(path):
    return json.loads(path.read_text())


def immutable(path, value):
    if path.exists():
        assert read(path) == value, ('immutable_record_changed', str(path))
    else:
        atomic(path, value)


def source_hashes():
    directory = Path(__file__).parent
    names = ['advance_reproduction.py', 'launch_teacher.py', 'teacher_pseudo.py',
             'gat_loso_inputs.py', 'gat_loso_protocol.py', 'gat_loso_run.py', 'gat_loso_objective.py',
             'launch_gat_loso.py', 'run_allocated.py', 'gat_teacher_benchmark.py',
             'plot_loso_report.py', 'projection_audit.py']
    from .mixed_teacher import source_hashes as teacher_hashes
    from .loso_protocol import source_hashes as reference_hashes
    return dict(pipeline={n: digest(directory / n) for n in names},
                teacher=teacher_hashes(), reference=reference_hashes())


def plan():
    teacher_jobs = read(TEACHER / 'jobs.json')
    checked = read(BASE / 'stable_target_preflight/summary.json')
    assert checked['status'] == 'passed' and checked['cases'] == 6450
    assert checked['objective_source_sha256'] == digest(Path(__file__).parent / 'gat_loso_objective.py')
    return dict(variant='T02', modes=MODES, selection_data=SELECTION_DATA,
                recipe_rule='Lowest epoch1 equal-source validation mean of heat BCE + inout BCE; exact tie favors paper_uniform',
                checkpoint_rule='Lowest equal-source validation loss over all eight mixed epochs; earliest tie',
                no_MVGT_test_tuning=True, sources=source_hashes(),
                stable_target_preflight_sha256=digest(BASE / 'stable_target_preflight/summary.json'),
                revision='v2: stable evaluation of Eq17 for the unstarted main method; original reference, GF and mixed teacher training remain unchanged',
                pilot_jobs={m: teacher_jobs[f'mixed_T02_{m}_pilot']['id'] for m in MODES},
                stages=['choose', 'freeze-teacher', 'pseudo', 'launch-main', 'reports'],
                main_runs='Four LOSO folds x seeds42,43, independent single-GPU jobs after preflight',
                allowed_nodes=['gpu03', 'gpu07'], maximum_GPUs=16)


def verify_plan():
    stored = read(OUT / 'plan.json')
    assert stored == plan(), 'Continuation plan or source changed'
    return stored


def submit(key, stage, dependencies=(), gpu=False, memory=8, minutes=60, module=None):
    OUT.mkdir(parents=True, exist_ok=True)
    with (REGISTRY / 'scheduler.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        jobs_path = OUT / 'jobs.json'
        jobs = read(jobs_path) if jobs_path.exists() else {}
        if key in jobs:
            return jobs[key]['id']
        before = account()
        assert all(j['request'] and set(j['request']) <= {'gpu03', 'gpu07'}
                   for j in before['jobs'] if j['state'] == 'PENDING')
        cpu = 4 if gpu else 2
        capacities = {}
        used = {}
        for node, raw in before['nodes'].items():
            allocation = re.search(r'AllocTRES=([^\n]*)', raw).group(1)
            match = re.search(r'(?:^|,)gres/gpu=(\d+)', allocation)
            used[node] = int(match.group(1)) if match else 0
            free_cpu = int(re.search(r'CPUTot=(\d+)', raw).group(1)) - int(re.search(r'CPUAlloc=(\d+)', raw).group(1))
            free_mem = int(re.search(r'RealMemory=(\d+)', raw).group(1)) - int(re.search(r'AllocMem=(\d+)', raw).group(1))
            capacities[node] = min(free_cpu // cpu, free_mem // (memory * 1024), 8 - used[node] if gpu else 128)
        fit = [n for n in capacities if capacities[n] > 0]
        node = max(fit, key=lambda n: used[n]) if fit else max(capacities, key=capacities.get)
        command = ['env', 'PYTHONPATH=' + str(ROOT / 'src'), 'OMP_NUM_THREADS=2',
                   'MKL_NUM_THREADS=2', 'OPENBLAS_NUM_THREADS=2', 'NUMPY_MADVISE_HUGEPAGE=0',
                   'XFORMERS_DISABLED=1', 'HF_HUB_OFFLINE=1',
                   str(ROOT / 'envs/selfmvgte/bin/python'), '-u', '-m',
                   'experiments.selfmvgte_reproduce_v1.' + (module or 'advance_reproduction')]
        if not module:
            command.append(stage)
        wrapper = [str(ROOT / 'envs/selfmvgte/bin/python'), '-u', '-m',
                   'experiments.selfmvgte_reproduce_v1.run_allocated', '--record',
                   str(OUT / 'allocations' / (key + '_%j.json')), '--'] + command
        args = ['sbatch', '--parsable', '--partition=gpu', '--nodes=1', '--ntasks=1',
                '--nodelist=' + node, '--cpus-per-task=' + str(cpu), '--mem=' + str(memory) + 'G',
                '--time=' + str(minutes), '--job-name=SRC_' + key, '--chdir=' + str(ROOT / 'src'),
                '--output=' + str(OUT / (key + '_%j.log'))]
        if gpu:
            args += ['--gres=gpu:rtx_5090:1']
        if dependencies:
            args += ['--dependency=afterok:' + ':'.join(dependencies), '--kill-on-invalid-dep=yes']
        atomic(OUT / (key + '_account_before.json'), before)
        job = subprocess.check_output(args + ['--wrap', shlex.join(wrapper)], text=True).strip().split(';')[0]
        jobs[key] = dict(id=job, node=node, gpus=int(gpu), cpus=cpu, memory_GB=memory,
                         dependencies=list(dependencies), command=command, allocation_wrapper=wrapper,
                         plan_sha256=digest(OUT / 'plan.json'))
        atomic(jobs_path, jobs)
        registry_path = REGISTRY / 'registry.json'
        registry = read(registry_path)
        backup = OUT / (key + '_registry_before.json')
        if not backup.exists():
            shutil.copy2(registry_path, backup)
        registry.setdefault('batches', {})[str(OUT)] = dict(tasks=jobs, allowed_nodes=['gpu03', 'gpu07'],
            global_gpu_limit=16, policy='Finite source-selected continuation; actual computation dependencies only')
        atomic(registry_path, registry)
        atomic(OUT / (key + '_account_after.json'), account())
        print('CONTINUATION_SUBMITTED', key, json.dumps(jobs[key]), flush=True)
        return job


def choose_recipe():
    from . import mixed_teacher as mixed
    from . import launch_teacher
    histories = {}
    for mode in MODES:
        d = mixed.BASE / 'T02' / mode
        status = read(d / 'status.json')
        assert status['status'] == 'partial' and status['epochs'] == 1
        assert status['config_sha256'] == digest(d / 'config.json')
        assert status['checkpoint_sha256'] == digest(d / 'best_loss.pt')
        configuration = read(d / 'config.json')
        assert configuration['sources'] == mixed.source_hashes() and configuration['world_size'] == 8
        history = read(d / 'history.json')
        assert len(history) == 1 and history[0]['epoch'] == 1
        score = history[0]['validation']['selection_loss']
        source_scores = history[0]['validation']['sources']
        assert set(source_scores) == {'gf', 'vat'}
        assert math.isfinite(score) and abs(score - sum(s['selection_loss'] for s in source_scores.values()) / 2) < 1e-12
        for source in source_scores.values():
            assert source['samples'] == 1024
            assert all(math.isfinite(source[k]) for k in ['heat_bce', 'inout_bce', 'mean_l2', 'selection_loss'])
        histories[mode] = history
    selected = min(MODES, key=lambda m: histories[m][0]['validation']['selection_loss'])
    decision = dict(variant='T02', lr_mode=selected, selection_data=SELECTION_DATA,
                    pilot_histories=histories, rule=verify_plan()['recipe_rule'],
                    plan_sha256=digest(OUT / 'plan.json'))
    immutable(mixed.BASE / 'recipe_decision.json', decision)
    print('SOURCE_RECIPE_SELECTED', json.dumps(decision), flush=True)
    launch_teacher.main(SimpleNamespace(stage='mixed-finish', variant='T02', lr_mode=selected,
        gpus=8, node=None, allocation_reason=None))
    job = read(TEACHER / 'jobs.json')[f'mixed_T02_{selected}_finish']['id']
    submit('freeze_teacher', 'freeze-teacher', [job])


def freeze_teacher():
    from . import mixed_teacher as mixed
    import torch
    decision = read(mixed.BASE / 'recipe_decision.json')
    assert decision['selection_data'] == SELECTION_DATA
    mode = decision['lr_mode']
    d = mixed.BASE / 'T02' / mode
    status = read(d / 'status.json')
    assert status['status'] == 'mixed_complete' and status['epochs'] == 8
    assert status['config_sha256'] == digest(d / 'config.json')
    assert status['checkpoint_sha256'] == digest(d / 'best_loss.pt')
    history = read(d / 'history.json')
    assert [r['epoch'] for r in history] == list(range(1, 9))
    assert all(math.isfinite(r['validation']['selection_loss']) for r in history)
    selected = min(history, key=lambda r: r['validation']['selection_loss'])
    checkpoint = torch.load(d / 'best_loss.pt', map_location='cpu', weights_only=False)
    assert selected['epoch'] == status['selected_epoch'] == checkpoint['epoch']
    assert checkpoint['config'] == read(d / 'config.json')
    assert checkpoint['config']['sources'] == mixed.source_hashes()
    assert checkpoint['validation'] == selected['validation']
    selection = dict(variant='T02', lr_mode=mode, selection_data=SELECTION_DATA,
                     checkpoint_sha256=status['checkpoint_sha256'], selected_epoch=selected['epoch'],
                     validation=selected['validation'], config_sha256=status['config_sha256'],
                     recipe_decision_sha256=digest(mixed.BASE / 'recipe_decision.json'),
                     plan_sha256=digest(OUT / 'plan.json'), history_sha256=digest(d / 'history.json'))
    immutable(mixed.BASE / 'teacher_selection.json', selection)
    print('SOURCE_TEACHER_FROZEN', json.dumps(selection), flush=True)
    pseudo_job = submit('pseudo', 'pseudo', gpu=True, memory=32, minutes=120)
    submit('launch_main', 'launch-main', [pseudo_job], memory=8, minutes=90)


def main(stage):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / (stage + '.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if stage == 'start':
            immutable(OUT / 'plan.json', plan())
            p = verify_plan()
            # Start while both pilot jobs are still active in Slurm. Once
            # registered, replaying this entry returns the existing JobID.
            existing = read(OUT / 'jobs.json') if (OUT / 'jobs.json').exists() else {}
            if 'choose' not in existing:
                for job in p['pilot_jobs'].values():
                    raw = subprocess.check_output(['scontrol', 'show', 'job', job], text=True)
                    assert re.search(r'JobState=(PENDING|RUNNING|CONFIGURING|COMPLETING)\b', raw)
            submit('choose', 'choose', list(p['pilot_jobs'].values()))
            return
        verify_plan()
        if stage == 'choose':
            choose_recipe()
        elif stage == 'freeze-teacher':
            freeze_teacher()
        elif stage == 'pseudo':
            import torch
            from . import teacher_pseudo, gat_loso_inputs
            torch.set_num_threads(2)
            selected = read(TEACHER / 'mixed/teacher_selection.json')
            teacher_pseudo.run(selected['variant'], selected['lr_mode'])
            gat_loso_inputs.bind(selected['variant'], selected['lr_mode'])
        elif stage == 'launch-main':
            from . import launch_gat_loso
            launch_gat_loso.main()
            jobs = read(MAIN / 'jobs.json')
            submit('teacher_benchmark', '', [jobs['check']['id']], module='gat_teacher_benchmark')
            submit('reports', 'reports', [jobs['report']['id']], memory=8)
        elif stage == 'reports':
            from . import projection_audit, plot_loso_report
            result = read(MAIN / 'report/summary.json')
            assert result['status'] == 'complete' and result['completed'] == 8
            projection_audit.main(use_main=True)
            plot_loso_report.plot(MAIN)
        atomic(OUT / (stage + '_complete.json'), dict(stage=stage, status='complete',
            time=datetime.now().astimezone().isoformat(), plan_sha256=digest(OUT / 'plan.json')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['start', 'choose', 'freeze-teacher', 'pseudo', 'launch-main', 'reports'])
    main(parser.parse_args().stage)
