"""Resume preempted EgoBody jobs from validated checkpoints; preserve frozen code."""
import importlib.util
import json
from pathlib import Path
import re
import shutil
import subprocess
import torch

ROOT = Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project')
spec = importlib.util.spec_from_file_location('egobody_amendment', ROOT / 'src/scripts/egobody_drop_h52_20261025.py')
a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a)

def state(jid):
    result = subprocess.check_output(['sacct', '-X', '-n', '-P', '-j', jid, '--format=JobID,State'], text=True)
    matches = [line.split('|')[1] for line in result.splitlines() if line.split('|')[0] == jid]
    assert len(matches) == 1, (jid, matches)
    return matches[0]

def main():
    torch.set_num_threads(2)
    p = a.verify()
    ph = a.digest(a.OUT / 'protocol.json')
    pre = a.read(a.OUT / 'preflight.json')
    assert pre['status'] == 'passed' and pre['protocol_sha256'] == ph
    assert pre['prepared_sha256'] == a.digest(a.OUT / 'prepared.json')
    jobs = a.read(a.OUT / 'training_jobs.json')
    train_keys = [f'{f}_s{s}' for f in p['policy']['folds'] for s in [42, 43]]
    pending = [k for k in train_keys if state(jobs[k]['id']) == 'PREEMPTED']
    if not pending:
        print('NO_PREEMPTED_JOBS', flush=True)
        return
    stamp = a.now().replace(':', '').replace('-', '')
    record_dir = a.OUT / 'recovery' / stamp
    record_dir.mkdir(parents=True)
    shutil.copy2(Path(__file__), record_dir / Path(__file__).name)
    for name in ['training_jobs.json', 'launch_complete.json', 'submission_status.json']:
        shutil.copy2(a.OUT / name, record_dir / name)
    evidence = {}
    for key in pending:
        fold, seed_text = key.rsplit('_s', 1)
        seed = int(seed_text)
        d = a.OUT / fold / f'seed{seed}' / 'C0400'
        ck = torch.load(d / 'last.pt', map_location='cpu', weights_only=False)
        cfg = a.read(d / 'config.json')
        assert ck['protocol_sha256'] == ph and ck['fold'] == fold and ck['seed'] == seed
        assert ck['initial_state_sha256'] == cfg['initial_state_sha256']
        assert ck['history'] == a.read(d / 'history.json') and ck['history'][-1]['epoch'] == ck['epoch']
        assert all(k in ck for k in ['optimizer', 'rng_cpu', 'rng_cuda', 'rng_numpy', 'rng_python', 'bad'])
        assert all(torch.isfinite(x).all() for x in ck['state_dict'].values() if x.is_floating_point())
        best = torch.load(d / 'best_3d.pt', map_location='cpu', weights_only=True)
        assert best['protocol_sha256'] == ph and best['epoch'] <= ck['epoch']
        evidence[key] = dict(old_job_id=jobs[key]['id'],checkpoint=str(d / 'last.pt'),
            checkpoint_sha256=a.digest(d / 'last.pt'),completed_epoch=ck['epoch'],resume_epoch=ck['epoch']+1,
            original_allocation=a.read(d / 'allocation.json'))
        del ck, best
    a.save(record_dir / 'checkpoint_audit.json', evidence)
    a.save(record_dir / 'account_before.json', a.account_audit())
    report = jobs['report']['id']
    assert state(report) == 'PENDING'
    subprocess.check_call(['scontrol', 'hold', report])
    # If an operation fails, the report stays held until the journal can be repaired.
    a.save(record_dir / 'journal.json', dict(status='report_held', report_id=report, checked_utc=a.now()))
    for key in pending:
        old = jobs[key]
        assert state(old['id']) == 'PREEMPTED', 'job status changed before resubmit'
        fold, seed = key.rsplit('_s', 1)
        job = a.submit_job(old['name'] + '_R1', 'task', node='gpu03,gpu07', gpu=True,
            extra=['--fold', fold, '--seed', seed], memory='16G', limit='2-20:00:00')
        job.update(resumes_job_id=old['id'],resume_checkpoint=evidence[key],
                   preflight_dependency_satisfied_by=str(a.OUT / 'preflight.json'))
        jobs[key] = job
        a.save(a.OUT / 'training_jobs.json', jobs)
        evidence[key]['new_job_id'] = job['id']
        a.save(record_dir / 'journal.json', dict(status='resubmitting', replacements=evidence, updated_utc=a.now()))
        print('RESUBMITTED', key, old['id'], '->', job['id'], flush=True)
    dependencies = 'afterany:' + ':'.join(jobs[k]['id'] for k in train_keys)
    subprocess.check_call(['scontrol', 'update', 'JobId='+report, 'Dependency='+dependencies])
    jobs['report']['dependencies'] = dependencies
    jobs['report']['updated_utc'] = a.now()
    a.save(a.OUT / 'training_jobs.json', jobs)
    launched = a.read(a.OUT / 'launch_complete.json')
    launched.update(jobs=jobs, latest_recovery=str(record_dir), updated_utc=a.now())
    a.save(a.OUT / 'launch_complete.json', launched)
    detail = subprocess.check_output(['scontrol', 'show', 'job', report], text=True)
    assert all('afterany:'+jobs[k]['id'] in detail for k in pending)
    subprocess.check_call(['scontrol', 'release', report])
    a.save(record_dir / 'journal.json', dict(status='complete', replacements=evidence,report_id=report,
        report_dependencies=dependencies,checkpoint_and_preflight_verified=True, completed_utc=a.now()))
    a.save(a.OUT / 'latest_recovery.json',dict(status='complete', record_dir=str(record_dir),
        replacements=evidence, report_id=report, completed_utc=a.now()))
    print('RECOVERED', len(pending), 'REPORT_DEPENDENCIES_UPDATED', report, flush=True)

if __name__ == '__main__':
    main()
