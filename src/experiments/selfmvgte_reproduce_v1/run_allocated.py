"""Persist Slurm's allocation before short jobs release their physical GPUs."""
import argparse
import json
import os
import re
import socket
import subprocess
from datetime import datetime,timezone
from pathlib import Path
from zoneinfo import ZoneInfo


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--record',required=True)
    parser.add_argument('command',nargs=argparse.REMAINDER)
    args=parser.parse_args();command=args.command
    if command and command[0]=='--':command=command[1:]
    assert command
    job=os.environ['SLURM_JOB_ID'];node=os.environ.get('SLURMD_NODENAME',socket.gethostname())
    assert node in ['gpu03','gpu07'],node
    query=subprocess.run(['scontrol','show','job','-dd',job],capture_output=True,text=True)
    values=dict(re.findall(r'(\w+)=(\S+)',query.stdout))
    actual_start=None
    if values.get('StartTime') not in [None,'Unknown']:
        actual_start=datetime.fromisoformat(values['StartTime']).replace(tzinfo=ZoneInfo('Asia/Shanghai')).astimezone(ZoneInfo('America/New_York')).isoformat()
    indices=re.findall(r'IDX:([^)]*)',query.stdout)
    record=dict(job_id=job,job_name=values.get('JobName',os.environ.get('SLURM_JOB_NAME')),node=node,
        physical_gpu_IDX=indices,physical_gpu_IDX_source='scontrol show job -dd' if indices else None,
        slurm_job_gpus=os.environ.get('SLURM_JOB_GPUS'),slurm_step_gpus=os.environ.get('SLURM_STEP_GPUS'),
        allocated_tres=values.get('AllocTRES'),actual_start_EDT=actual_start,
        entry_UTC=datetime.now(timezone.utc).isoformat(),cluster_time_zone='Asia/Shanghai')
    path=Path(args.record.replace('%j',job));path.parent.mkdir(parents=True,exist_ok=True)
    data=json.loads(path.read_text()) if path.exists() else dict(events=[])
    data['events'].append(record)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2));tmp.replace(path)
    print('SLURM_ALLOCATION',json.dumps(record),flush=True)
    os.execvp(command[0],command)


if __name__=='__main__':main()
