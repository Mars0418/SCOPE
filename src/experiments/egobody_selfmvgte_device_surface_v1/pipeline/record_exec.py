import argparse,os
from pathlib import Path
from .common import atomic
from .prepare import allocation
def main():
 p=argparse.ArgumentParser();p.add_argument('--record',required=True);p.add_argument('command',nargs=argparse.REMAINDER);a=p.parse_args()
 command=a.command[1:] if a.command and a.command[0]=='--' else a.command
 if not command:raise ValueError('missing child command')
 record=allocation();atomic(Path(a.record.replace('%j',str(record['job_id']))),record)
 print('ACTUAL_ALLOCATION',record,flush=True)
 os.execvp(command[0],command)
if __name__=='__main__':main()
