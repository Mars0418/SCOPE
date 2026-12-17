"""One Slurm task per independent work item; runtime allocation recorded before work."""
import sys,subprocess,traceback
from .common import *
def main():
 spec=load(OUT/'tasks.json')[int(sys.argv[1])]
 jid=os.environ.get('SLURM_JOB_ID','interactive');aid=os.environ.get('SLURM_ARRAY_TASK_ID')
 receipt=OUT/'job_events'/(jid+('_'+aid if aid else '')+'.json')
 raw=subprocess.run(['scontrol','show','job','-dd',jid],text=True,capture_output=True).stdout if jid!='interactive' else ''
 write(receipt,dict(spec=spec,jobid=jid,array_index=aid,observed_start_utc=now(),allocation=raw,status='started'))
 try:
  kind=spec['kind'];cfg=Config(**spec['config']) if 'config' in spec else None
  if kind=='checks':
   from .checks import main as run;run()
  elif kind=='prepare':
   from .prepare import main as run;run(cfg)
  elif kind=='train':
   from .train import main as run;run(cfg)
  elif kind=='upstream':
   from .upstream import main as run;run()
  elif kind=='geometry':
   from .geometry import main as run;run(spec.get('shard',0),4,spec.get('smoke',False))
  elif kind=='reuse':
   from .report import reuse;reuse()
  elif kind=='report':
   from .report import allocations;allocations()
  else:raise ValueError(kind)
  write(receipt,dict(spec=spec,jobid=jid,array_index=aid,allocation=raw,status='complete',ended_utc=now()))
 except BaseException as e:
  write(receipt,dict(spec=spec,jobid=jid,array_index=aid,allocation=raw,status='failed',ended_utc=now(),error=repr(e),traceback=traceback.format_exc()));raise
 finally:
  if spec['kind'] in ['train','reuse','report']:
   from .report import aggregate;aggregate()
if __name__=='__main__':main()
