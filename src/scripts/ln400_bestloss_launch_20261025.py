"""Submit four short CPU evaluation jobs and a dependent report on allowed nodes."""
import datetime
import fcntl
import json
from pathlib import Path
import re
import shlex
import shutil
import subprocess
from zoneinfo import ZoneInfo
from ln400_bestloss_20261025 import ROOT, DEST, FOLDS, save, read


def output(args):
    return subprocess.check_output(args, text=True).strip()


def audit():
    nodes = set(output(['sinfo', '-N', '-h', '-p', 'gpu', '-o', '%N']).split())
    records = []
    for jid in output(['squeue', '-h', '-r', '-u', 'hanyt22', '-o', '%i']).split():
        raw = output(['scontrol', 'show', 'job', '-dd', jid])
        d = dict(re.findall(r'\b(\w+)=(\S+)', raw.split('SubmitLine=')[0]))
        required = d.get('ReqNodeList', '(null)')
        excluded = d.get('ExcNodeList', '(null)')
        possible = set(output(['scontrol', 'show', 'hostnames', required]).split()) if required != '(null)' else nodes.copy()
        if excluded != '(null)': possible -= set(output(['scontrol', 'show', 'hostnames', excluded]).split())
        assert possible <= {'gpu03', 'gpu07'}, (jid, possible)
        records.append(dict(id=jid, name=d['JobName'], state=d['JobState'], allowed_nodes=sorted(possible), raw=raw))
    return records


def main():
    registry_dir = ROOT / 'outputs/two_gpu_scheduler_v1'
    with (registry_dir / 'scheduler.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert read(DEST / 'checkpoint_audit.json')['status'] == 'passed'
        assert not (DEST / 'jobs.json').exists(), 'Already submitted'
        save(DEST / 'account_node_audit.json', audit())
        (DEST / 'logs').mkdir(exist_ok=True)
        jobs = {}
        env = ['env', 'PYTHONPATH=' + str(ROOT / 'src'), 'OMP_NUM_THREADS=2', 'MKL_NUM_THREADS=2',
               'OPENBLAS_NUM_THREADS=2', 'HF_HUB_OFFLINE=1', 'XFORMERS_DISABLED=1',
               str(ROOT / 'envs/selfmvgte/bin/python'), '-u', str(ROOT / 'src/scripts/ln400_bestloss_20261025.py')]
        def submit(key, node, args, deps=None):
            flags = ['sbatch', '--parsable', '--partition=gpu', '--nodes=1', '--ntasks=1', '--nodelist=' + node,
                     '--cpus-per-task=' + ('2' if key == 'report' else '4'), '--mem=' + ('4G' if key == 'report' else '24G'),
                     '--time=' + ('00:10:00' if key == 'report' else '00:45:00'), '--job-name=LNloss_' + key,
                     '--chdir=' + str(ROOT / 'src'), '--output=' + str(DEST / 'logs' / (key + '_%j.log'))]
            if deps: flags += ['--dependency=afterok:' + ':'.join(deps), '--kill-on-invalid-dep=yes']
            jid = output(flags + ['--wrap', shlex.join(env + args)]).split(';')[0]
            assert jid.isdigit()
            jobs[key] = dict(id=jid, name='LNloss_' + key, node=node, gpu_requested=0, dependencies=deps or [],
                             command=env + args, submitted_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
            save(DEST / 'jobs.json', jobs)
            print('SUBMITTED', key, jid, node, 'CPU_ONLY', flush=True)
            return jid
        ids = [submit(fold, 'gpu03' if i < 2 else 'gpu07', ['evaluate', '--fold', fold]) for i, fold in enumerate(FOLDS)]
        submit('report', 'gpu03', ['aggregate'], ids)
        path = registry_dir / 'registry.json'; registry = read(path)
        shutil.copy2(path, DEST / 'scheduler_registry.before.json')
        registry['batches'][str(DEST)] = dict(tasks=jobs, policy='Saved best-loss weights; CPU-only inference; four independent folds; true report dependency')
        save(path, registry)
        snapshot = []
        for key, j in jobs.items():
            raw = output(['scontrol', 'show', 'job', '-dd', j['id']])
            fields = dict(re.findall(r'\b(\w+)=(\S+)', raw.split('SubmitLine=')[0]))
            started = fields.get('StartTime') if fields['JobState'] == 'RUNNING' else None
            if started: started = datetime.datetime.fromisoformat(started).replace(tzinfo=ZoneInfo('Asia/Shanghai')).astimezone(ZoneInfo('America/New_York')).isoformat()
            record = dict(key=key, id=j['id'], name=j['name'], state=fields['JobState'], reason=fields['Reason'],
                          requested_node=j['node'], actual_node=fields.get('NodeList') if started else None,
                          physical_gpu_idx=None, gpu_requested=0, actual_start_new_york=started)
            snapshot.append(record); print('STATUS', json.dumps(record), flush=True)
        save(DEST / 'submission_status.json', snapshot)


if __name__ == '__main__': main()
