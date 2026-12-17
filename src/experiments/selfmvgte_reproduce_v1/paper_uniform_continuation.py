"""Complete the explicitly stated 1e-5 mixed teacher recipe in a new branch.

This is a fidelity experiment, not a new MVGT-test-selected recipe search.
The completed epoch1 pilot is copied byte-for-byte; the immutable trainer,
optimizer, RNG, batch60 and world8 continue through epoch8. Prior experiments
and the original source-validation recipe decision remain untouched.
"""
import argparse
import copy
import fcntl
import json
import os
import re
import shlex
import shutil
import subprocess
from pathlib import Path

from experiments.selfmvgte_paper_v2.common import ROOT, atomic, digest
from .launch_diagnostics import REGISTRY, account
from . import advance_reproduction as prior
from . import mixed_teacher as mixed
from .loso_protocol import prohibit_gaze_GT

BASE = ROOT / 'outputs/selfmvgte_reproduce_v1/paper_uniform_v1'
SOURCE = BASE / 'source_training'
MAIN = BASE / 'loso'
PILOT = mixed.parallel.BASE / 'mixed/T02/paper_uniform'
PILOT_NAMES = ['config.json', 'status.json', 'history.json', 'initial_validation.json',
               'progress.json', 'epoch01.pt', 'best_loss.pt', 'last.pt']
MODULE = 'experiments.selfmvgte_reproduce_v1.paper_uniform_continuation'
SCENES = ['Commons', 'Kitchen', 'Lab', 'Shop']
SELECTION_DATA = 'GF/VAT source validation only; no MVGT GT or source test'


def read(path):
    return json.loads(path.read_text())


def immutable(path, value):
    if path.exists():
        assert read(path) == value, ('immutable_changed', str(path))
    else:
        atomic(path, value)


def specification():
    paper = BASE / 'reference/arxiv.tex'
    quote = 'finetune it on both GazeFollow and VideoAttentionTarget for 8 epochs with a learning rate of 1e-5'
    assert quote in paper.read_text()
    status = read(PILOT / 'status.json')
    assert status['status'] == 'partial' and status['epochs'] == 1
    assert status['checkpoint_sha256'] == digest(PILOT / 'best_loss.pt')
    assert status['config_sha256'] == digest(PILOT / 'config.json')
    config = read(PILOT / 'config.json')
    assert config['world_size'] == 8 and config['effective_batch'] == 60
    assert config['lr_inout'] == config['lr_non_inout'] == 1e-5
    assert config['sources'] == mixed.source_hashes()
    return dict(scope='Complete literal uniform1e-5 teacher recipe and four-fold/two-seed Table1 evaluation',
        reason='Paper explicitly states 1e-5 in mixed stage; original uniform branch stopped after one pilot epoch. Complete it regardless of prior MVGT test scores.',
        paper=dict(url='https://arxiv.org/abs/2609.07415', quote=quote, sha256=digest(paper)),
        source_sha256=digest(__file__), frozen_sources=prior.source_hashes(),
        prior_main_protocol_sha256=digest(prior.MAIN / 'protocol.json'),
        prior_recipe_decision_sha256=digest(mixed.parallel.BASE / 'mixed/recipe_decision.json'),
        pilot_files={name: digest(PILOT / name) for name in PILOT_NAMES},
        source_preflight_sha256=digest(mixed.parallel.BASE / 'mixed/preflight.json'),
        source_training=dict(variant='T02', lr_mode='paper_uniform', epochs=8, continue_from_epoch=1,
            world_size=8, effective_batch=60, lr_all_trainable=1e-5,
            checkpoint='Minimum equal-source GF/VAT validation mean of heat BCE + inout BCE, earliest tie'),
        final_evaluation=dict(folds=SCENES, seeds=[42,43], checkpoint='minimum validation pseudo loss',
            inherited='same frozen geometry, candidate points, label masks, scorer, loss, splits and 3D training configuration as gat_teacher_loso_v1'),
        no_MVGT_test_selection=True,
        disclosure='Prior MVGT results are already known. This is an explicitly motivated protocol completion, not a new blind test or proof of the unpublished author implementation.',
        runtime_redirection='Only mixed.BASE and new main output/protocol globals are redirected; underlying frozen trainer/model/input files are unchanged.',
        allowed_nodes=['gpu03','gpu07'], maximum_GPUs=16)


def verify():
    plan = read(BASE / 'plan.json')
    assert plan == specification(), 'Branch plan, original files or sources changed'
    return plan


def initialize():
    BASE.mkdir(parents=True, exist_ok=True)
    with (BASE / 'initialization.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with prohibit_gaze_GT():
            prior.verify_plan()
            immutable(BASE / 'plan.json', specification())
            plan = verify()
            if (BASE / 'initialization.json').exists():
                assert read(BASE / 'initialization.json')['plan_sha256'] == digest(BASE / 'plan.json')
                return
            assert not SOURCE.exists(), 'Incomplete initialization requires inspection before proceeding'
            staging = BASE / 'source_training_staging'
            assert not staging.exists(), 'Interrupted staging requires inspection'
            dest = staging / 'T02/paper_uniform'; dest.mkdir(parents=True)
            for name in PILOT_NAMES:
                shutil.copy2(PILOT / name, dest / name)
                assert digest(dest / name) == plan['pilot_files'][name]
            shutil.copy2(mixed.parallel.BASE / 'mixed/preflight.json', staging / 'preflight.json')
            import torch
            checkpoint = torch.load(dest / 'last.pt', map_location='cpu', weights_only=False)
            assert checkpoint['epoch'] == 1 and checkpoint['complete']
            assert checkpoint['config'] == read(dest / 'config.json')
            assert checkpoint['history'] == read(dest / 'history.json')
            assert len(checkpoint['rank_states']) == 8
            steps = sorted({int(v['step']) for v in checkpoint['optimizer']['state'].values()})
            assert steps == [4069] and checkpoint['next_group'] == 4069
            assert all(g['lr'] == 1e-5 for g in checkpoint['optimizer']['param_groups'])
            assert all('rng' in x for x in checkpoint['rank_states'])
            staging.replace(SOURCE)
            atomic(BASE / 'initialization.json', dict(status='passed', plan_sha256=digest(BASE / 'plan.json'),
                copied_pilot_sha256=plan['pilot_files'], optimizer_steps=steps,
                world_size=8, rank_rng_states=8, first_new_epoch=2, original_pilot_unchanged=True,
                source_preflight_reused='Same frozen source trainer, data and world size; copy and resume only'))
            snapshot = BASE / 'source_snapshot'; snapshot.mkdir(exist_ok=True)
            shutil.copy2(__file__, snapshot / Path(__file__).name)
    print('UNIFORM_INITIALIZED', (BASE / 'initialization.json').read_text(), flush=True)


def command(stage, gpus=0, extra=()):
    result = ['env', 'PYTHONPATH=' + str(ROOT / 'src'), 'OMP_NUM_THREADS=2', 'MKL_NUM_THREADS=2',
              'OPENBLAS_NUM_THREADS=2', 'NUMPY_MADVISE_HUGEPAGE=0', 'XFORMERS_DISABLED=1',
              'HF_HUB_OFFLINE=1', str(ROOT / 'envs/selfmvgte/bin/python'), '-u', '-m']
    if stage == 'source':
        assert gpus == 8
        result += ['torch.distributed.run', '--standalone', '--nnodes=1', '--nproc_per_node=8', '-m']
    result += [MODULE, stage, *extra]
    return result


def submit(stage, key=None, gpus=0, dependencies=(), extra=()):
    verify(); assert gpus in [0,1,8]
    key = key or stage
    cpus, memory = (32,128) if gpus == 8 else ((4,32) if gpus else (2,16))
    minutes = 240 if stage == 'source' else (180 if stage == 'task' else 60)
    with (REGISTRY / 'scheduler.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        jobs_path = BASE / 'jobs.json'; jobs = read(jobs_path) if jobs_path.exists() else {}
        if key in jobs:
            print('UNIFORM_ALREADY_REGISTERED', key, jobs[key]['id'], flush=True)
            return jobs[key]['id']
        before = account()
        assert all(j['request'] and set(j['request']) <= {'gpu03','gpu07'}
                   for j in before['jobs'] if j['state'] == 'PENDING')
        capacity, used, own = {}, {}, {}
        for node, raw in before['nodes'].items():
            allocation = re.search(r'AllocTRES=([^\n]*)', raw).group(1)
            match = re.search(r'(?:^|,)gres/gpu=(\d+)', allocation)
            used[node] = int(match.group(1)) if match else 0
            own[node] = sum(j['node'] == node and j['state'] in ['RUNNING','COMPLETING'] for j in before['jobs'])
            free_cpu = int(re.search(r'CPUTot=(\d+)', raw).group(1)) - int(re.search(r'CPUAlloc=(\d+)', raw).group(1))
            free_memory = int(re.search(r'RealMemory=(\d+)', raw).group(1)) - int(re.search(r'AllocMem=(\d+)', raw).group(1))
            capacity[node] = min(free_cpu // cpus, free_memory // (memory * 1024), (8-used[node]) // gpus if gpus else 128)
        fit = [n for n in capacity if capacity[n] > 0]
        node = max(fit, key=lambda n:(own[n],used[n])) if fit else max(capacity,key=lambda n:(capacity[n],own[n]))
        cmd = command(stage, gpus, extra)
        wrapped = [str(ROOT / 'envs/selfmvgte/bin/python'), '-u', '-m',
            'experiments.selfmvgte_reproduce_v1.run_allocated', '--record',
            str(BASE / 'allocations' / (key + '_%j.json')), '--', *cmd]
        (BASE / 'logs').mkdir(exist_ok=True)
        args = ['sbatch','--parsable','--partition=gpu','--nodes=1','--ntasks=1',
            '--nodelist='+node,'--cpus-per-task='+str(cpus),'--mem='+str(memory)+'G',
            '--time='+str(minutes),'--job-name=SU_'+key,'--chdir='+str(ROOT/'src'),
            '--output='+str(BASE/'logs'/(key+'_%j.log'))]
        if gpus: args += ['--gres=gpu:rtx_5090:'+str(gpus)]
        if dependencies: args += ['--dependency=afterok:'+':'.join(dependencies),'--kill-on-invalid-dep=yes']
        atomic(BASE / (key+'_account_before.json'),before)
        job = subprocess.check_output(args + ['--wrap',shlex.join(wrapped)],text=True).strip().split(';')[0]
        jobs[key] = dict(id=job,node=node,gpus=gpus,cpus=cpus,memory_GB=memory,
            dependencies=list(dependencies),command=cmd,allocation_wrapper=wrapped,
            plan_sha256=digest(BASE/'plan.json'))
        atomic(jobs_path,jobs)
        registry_path=REGISTRY/'registry.json'; registry=read(registry_path)
        backup=BASE/(key+'_registry_before.json')
        if not backup.exists():shutil.copy2(registry_path,backup)
        registry.setdefault('batches',{})[str(BASE)] = dict(tasks=jobs,allowed_nodes=['gpu03','gpu07'],
            global_gpu_limit=16,policy='One true 8GPU DDP teacher then independent single-GPU folds/seeds; only real dependencies')
        atomic(registry_path,registry);atomic(BASE/(key+'_account_after.json'),account())
        print('UNIFORM_SUBMITTED',key,json.dumps(jobs[key]),flush=True)
        return job


def configure_main():
    """Bind only this process to the new output; old protocol files survive."""
    from . import gat_loso_inputs as data, gat_loso_protocol as protocol
    mixed.BASE = SOURCE
    data.MAIN = MAIN; data.load_labels.cache_clear()
    protocol.OUT = MAIN
    protocol.POLICY = copy.deepcopy(protocol.POLICY)
    protocol.POLICY.update(scope='Table1 independent reproduction with complete uniform1e-5 source teacher',
        source_teacher_recipe='GF15 followed by GF+VAT8, all mixed trainable parameters LR1e-5',
        experiment_disclosure='Protocol-completion branch after earlier test exposure; source-only checkpoint selection, no test-driven setting selection')
    original_specification = protocol.specification
    def branch_specification():
        spec = original_specification()
        spec['uniform_continuation_plan_sha256'] = digest(BASE / 'plan.json')
        spec['sources'][str(Path(__file__).relative_to(ROOT/'src'))] = digest(__file__)
        return spec
    protocol.specification = branch_specification
    from . import gat_loso_run as run
    run.OUT = MAIN; run.POLICY = protocol.POLICY
    return data, protocol, run


def train_source():
    verify(); mixed.BASE = SOURCE
    rank, local, world = mixed.parallel.setup()
    try:
        assert world == 8
        with prohibit_gaze_GT():
            mixed.train('T02','paper_uniform',8,rank,world)
    finally:
        mixed.dist.destroy_process_group()


def freeze_teacher():
    import torch
    with prohibit_gaze_GT():
        verify()
        d=SOURCE/'T02/paper_uniform';status=read(d/'status.json');history=read(d/'history.json')
        assert status['status']=='mixed_complete' and status['epochs']==len(history)==8
        assert status['checkpoint_sha256']==digest(d/'best_loss.pt')
        assert status['config_sha256']==digest(d/'config.json')
        selected=min(history,key=lambda r:r['validation']['selection_loss'])
        ck=torch.load(d/'best_loss.pt',map_location='cpu',weights_only=False)
        assert selected['epoch']==status['selected_epoch']==ck['epoch']
        assert ck['config']==read(d/'config.json') and ck['validation']==selected['validation']
        immutable(SOURCE/'teacher_selection.json',dict(variant='T02',lr_mode='paper_uniform',
            selected_epoch=ck['epoch'],checkpoint_sha256=digest(d/'best_loss.pt'),
            selection_data=SELECTION_DATA,selection_rule=verify()['source_training']['checkpoint'],
            source_validation=selected['validation'],plan_sha256=digest(BASE/'plan.json')))
    submit('pseudo',gpus=1)


def execute(args):
    import torch
    torch.set_num_threads(2)
    if args.stage=='initialize':initialize();return
    verify()
    if args.stage=='submit':
        assert read(BASE/'initialization.json')['status']=='passed'
        wiring=read(BASE/'wiring_preflight.json')
        assert wiring['status']=='passed' and wiring['plan_sha256']==digest(BASE/'plan.json')
        source=submit('source',gpus=8)
        submit('freeze-teacher',dependencies=[source]);return
    if args.stage=='source':train_source();return
    if args.stage=='freeze-teacher':freeze_teacher();return
    data,protocol,run=configure_main()
    if args.stage=='wiring-check':
        assert run.OUT==protocol.OUT==data.MAIN==MAIN
        assert mixed.BASE==SOURCE and run.POLICY==protocol.POLICY
        assert str(MAIN)!=str(prior.MAIN)
        assert command('source',8)[-2:]==[MODULE,'source']
        assert command('task',1,['--fold','Lab','--seed','42'])[-4:]==['--fold','Lab','--seed','42']
        atomic(BASE/'wiring_preflight.json',dict(status='passed',plan_sha256=digest(BASE/'plan.json'),
            source_output=str(SOURCE),main_output=str(MAIN),note='Path/command checks only; main GPU preflight follows completed teacher/pseudo binding'))
        print('UNIFORM_WIRING_PASSED',flush=True);return
    if args.stage in ['pseudo','preflight','task']:
        assert os.environ.get('NUMPY_MADVISE_HUGEPAGE')=='0'
    if args.stage=='pseudo':
        from .teacher_pseudo import run as infer
        infer('T02','paper_uniform');data.bind('T02','paper_uniform')
        protocol.freeze();submit('preflight',gpus=1)
    elif args.stage=='preflight':
        run.preflight()
        jobs=[]
        for seed in [42,43]:
            for fold in SCENES:
                jobs.append(submit('task',key=f'{fold}_s{seed}',gpus=1,extra=['--fold',fold,'--seed',str(seed)]))
        submit('report',dependencies=jobs)
    elif args.stage=='task':
        assert args.fold in SCENES and args.seed in [42,43]
        d=MAIN/args.fold/f'seed{args.seed}';d.mkdir(parents=True,exist_ok=True)
        with (d/'task.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run.train(args.fold,args.seed);run.evaluate(args.fold,args.seed)
    elif args.stage=='report':
        run.report()
        from .plot_loso_report import plot
        plot(MAIN)
        from . import gat_teacher_benchmark as benchmark
        benchmark.MAIN=MAIN;benchmark.OUT=MAIN/'teacher_benchmark';benchmark.main()
        atomic(BASE/'completed.json',dict(status='experiments_complete',goal_complete=False,
            plan_sha256=digest(BASE/'plan.json'),summary_sha256=digest(MAIN/'report/summary.json'),
            note='Goal completion requires separate six-metric result and fidelity audit; experiment completion alone is insufficient.'))
    else:raise ValueError(args.stage)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['initialize','wiring-check','submit','source','freeze-teacher','pseudo','preflight','task','report'])
    parser.add_argument('--fold',choices=SCENES);parser.add_argument('--seed',type=int,choices=[42,43])
    execute(parser.parse_args())
