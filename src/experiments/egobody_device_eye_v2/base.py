from __future__ import annotations
import hashlib,json,os
from datetime import datetime,timezone
from pathlib import Path

ROOT=Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project')
OUT=ROOT/'outputs/egobody_device_eye_v2'
PARENT=ROOT/'outputs/egobody_gaze400_noh52_v1'
EYE_SOURCE='hololens_head_pose_translation_v2'
STORE=OUT/'cache'
GT=ROOT/'outputs/egobody_full_gt_20261021'
CAMERAS=['master','sub_1','sub_2','sub_3','sub_4']
SEEDS=[42,43]
RAW_SHARDS=64

def now():return datetime.now(timezone.utc).isoformat()
def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()
def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n');tmp.replace(path)
def read(path):return json.loads(Path(path).read_text())
def rows(path):
    with Path(path).open() as f:return [json.loads(line) for line in f]
def jsonl(path,values):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+'.tmp')
    with tmp.open('w') as f:
        for x in values:f.write(json.dumps(x,ensure_ascii=False,allow_nan=False)+'\n')
    tmp.replace(path)
def stem(sid):return sid.replace(':','_').replace('/','_')
def raw_dir(row):return STORE/'raw'/row['recording']/stem(row['sample_id'])
def raw_meta(row):return raw_dir(row)/'complete.json'
def room(scene):
    if scene.startswith('seminar_g110'):return 'seminar_g110'
    if scene.startswith('seminar_d78'):return 'seminar_d78'
    if scene.startswith('cnb_dlab'):return 'cnb_dlab'
    return scene
def allocation():
    return dict(job_id=os.environ.get('SLURM_JOB_ID'),node=os.environ.get('SLURMD_NODENAME'),
        job_gpu_indices=os.environ.get('SLURM_JOB_GPUS'),step_gpu_indices=os.environ.get('SLURM_STEP_GPUS'),
        cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),started_utc=now())
