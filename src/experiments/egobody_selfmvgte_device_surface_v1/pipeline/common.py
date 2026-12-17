"""Paths and deterministic I/O for the device-eye / surface-GT baseline."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,os
ROOT=Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project')
OUT=ROOT/'outputs/egobody_selfmvgte_device_surface_v1/run_v1'
CACHE=Path('/mnt/gpu07/disk1/zhangyichi/3DCVGTE_cache/egobody_selfmvgte_device_surface_v1')
MANIFEST=ROOT/'outputs/egobody_surface_official_v1'
CODE=Path(__file__).parent
CAMERAS=('master','sub_1','sub_2','sub_3','sub_4')
COUNTS={'train':63065,'val':14731,'test':46961}
TOTAL=sum(COUNTS.values())
def now():return datetime.now(timezone.utc).isoformat()
def read_json(path):return json.loads(Path(path).read_text())
def atomic(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp.'+str(os.getpid()))
    tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    tmp.replace(path)
def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def stem(sid):
    result=sid.replace(':','__').replace('/','__')
    assert result and not any(x in result for x in ['..','\\','\n'])
    return result
def cache_path(sid):
    return CACHE/'cache'/hashlib.sha256(sid.encode()).hexdigest()[:2]/(stem(sid)+'.npz')
def meta_path(sid):return cache_path(sid).with_suffix('.json')
def extraction_sources():
    names=['common.py','inputs.py','extract.py','geometry.py']
    return {n:digest(CODE/n) for n in names if (CODE/n).exists()}
def extraction_signature():
    return hashlib.sha256(json.dumps(extraction_sources(),sort_keys=True).encode()).hexdigest()
