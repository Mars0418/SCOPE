import json,hashlib,io,os,sys,datetime,subprocess
from pathlib import Path
import numpy as np
ROOT=Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project');OUT=ROOT/'outputs/gazed_gfie_rebuild_v1';SRC=ROOT/'src/experiments/gazed_gfie_rebuild_v1';OFFICIAL=ROOT/'third_party/gazed_official_source_v1';WEIGHT=ROOT/'models/gazed_official_v1'
sys.path.insert(0,str(OFFICIAL))
def readl(p):return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def atomic(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n');t.replace(p)
def writel(p,rows):
 p=Path(p);t=p.with_suffix('.tmp');t.write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in rows));t.replace(p)
def unit(a):
 a=np.asarray(a,dtype=np.float64);n=np.linalg.norm(a,axis=-1,keepdims=True)
 if not np.isfinite(a).all() or np.any(n<1e-10):raise ValueError('invalid_direction')
 return a/n
def angle(a,b):return np.degrees(np.arccos(np.clip((unit(a)*unit(b)).sum(-1),-1,1)))
def runtime(stage):
 j=os.environ.get('SLURM_JOB_ID');x=dict(stage=stage,job_id=j,node=os.environ.get('SLURMD_NODENAME'),cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
 if j:x['slurm_detail']=subprocess.check_output(['scontrol','show','job','-d',j],text=True)
 atomic(OUT/f'runtime_{stage}_{j}.json',x);print('RUNTIME',json.dumps(x),flush=True)
def path_for(row):return OUT/'inputs'/(row['sample_id'].replace('/','__')+'.npz')
