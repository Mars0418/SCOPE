"""Runtime-only scheduling adapters; frozen experiment sources stay unchanged."""
import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import sys


def loso(index, check=False):
    tasks = [(fold, seed) for fold in ['Commons', 'Kitchen', 'Lab', 'Shop'] for seed in [42, 43]]
    fold, seed = tasks[index]
    os.environ['MVGT_LOSO_FOLD'] = fold
    # Import without the legacy argv/rank-based eight-worker dispatcher.
    sys.argv = [__file__, 'standalone']
    from experiments.gaze_noise400_loso_v1 import worker
    worker.fold, worker.seed = fold, seed
    worker.inp.verify()
    cpu = json.loads((worker.inp.OUT / 'cpu_check.json').read_text())
    assert cpu['status'] == 'passed'
    assert cpu['protocol_sha256'] == worker.file_hash(worker.inp.OUT / 'protocol.json')
    assert worker.inp.FOLD == fold and worker.inp.SEEDS == [42, 43]
    if check:
        print('ADAPTER_CHECK_PASSED', fold, seed, flush=True)
        return
    assert os.environ.get('SLURM_PROCID') == '0', 'requires one genuine srun task'
    assert os.environ.get('SLURMD_NODENAME') in ['gpu03', 'gpu07']
    dest = worker.inp.OUT / f'seed{seed}' / 'C0400'
    dest.mkdir(parents=True, exist_ok=True)
    worker.atomic_json(dest / 'runtime_binding.json', dict(
        logical_experiment_index=index, fold=fold, seed=seed,
        slurm_task_rank=0, job_id=os.environ['SLURM_JOB_ID'],
        adapter=str(Path(__file__).resolve()), adapter_sha256=worker.file_hash(Path(__file__)),
        amendment='scheduler_20261024_split_loso_cancel_p04'))
    sys.argv = [__file__, 'task']
    worker.main()


def paper(stage):
    import torch
    from experiments.selfmvgte_paper_v2 import run, protocol, common
    torch.set_num_threads(2)
    protocol.verify()
    active = ['P01', 'P02', 'P03']
    exclusion = dict(variant='P04', seeds=[42, 43], status='cancelled_by_user',
                     reason='User cancelled P04 on 2026-10-24; original protocol retained')
    if stage == 'paper-check':
        from experiments.selfmvgte_paper_v2 import checks
        checks.VARIANTS = {v: spec for v, spec in common.VARIANTS.items() if v == 'P03'}
        checks.preflight('gat_token')
        dest = common.OUT / 'preflight_gat_token.json'
        data = json.loads(dest.read_text())
        data.update(active_variants=['P03'], excluded=[exclusion],
                    gt3d_target_depth_independent=None,
                    note='P04-specific GT3D test excluded; original protocol and P03 checks unchanged')
        assert [r['variant'] for r in data['results']] == ['P03']
        common.atomic(dest, data)
    else:
        # Rebind only the reporting module, never common.VARIANTS or POLICY.
        run.VARIANTS = {v: spec for v, spec in common.VARIANTS.items() if v in active}
        original_atomic = run.atomic
        def scoped_atomic(path, data):
            if path.name == 'summary.json':
                data = dict(data, expected=6, original_expected=8, active_variants=active,
                            excluded=[exclusion], runtime_scope_amendment='scheduler_20261024_split_loso_cancel_p04')
            original_atomic(path, data)
        run.atomic = scoped_atomic
        with contextlib.redirect_stdout(io.StringIO()):
            run.aggregate()
        result = json.loads((common.OUT / 'report/summary.json').read_text())
        assert result['expected'] == 6 and not any(x.startswith('P04') for x in result['missing'])
        print('REPORT', result['completed'], '/6; P04 cancelled by user', flush=True)
    # Verify that no runtime rebinding changed the frozen scientific protocol.
    protocol.verify()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['loso', 'paper-check', 'paper-report'])
    parser.add_argument('--index', type=int, choices=range(8))
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    if args.stage == 'loso':
        assert args.index is not None
        loso(args.index, args.check)
    else:
        paper(args.stage)
