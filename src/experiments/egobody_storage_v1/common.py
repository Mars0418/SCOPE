"""Resumable storage migration; all mutable state stays on the project disk."""
from pathlib import Path
import os,json,hashlib,datetime,shutil,subprocess,fcntl,time
ROOT=Path("/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project")
AUDIT=ROOT/"outputs/_storage_audit/egobody_storage_20261101"
EOS=Path("/mnt/eos/users/hanyt22/3DCVGTE/storage_20261101")
DATA=ROOT/"data/egobody_surface_official_v1"
RESERVE=100*2**30
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def save(p,o):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 t=p.with_name(p.name+".tmp");t.write_text(json.dumps(o,ensure_ascii=False,indent=2)+"\n");t.replace(p)
def read(p):return json.loads(Path(p).read_text())
def sha(p):
 h=hashlib.sha256()
 with Path(p).open("rb") as f:
  for b in iter(lambda:f.read(8*2**20),b""):h.update(b)
 return h.hexdigest()
def log(event,**kw):print(json.dumps(dict(utc=now(),event=event,**kw),ensure_ascii=False),flush=True)
def space(need=0):
 free=shutil.disk_usage(ROOT).free
 if free<RESERVE+need:raise RuntimeError(f"SPACE_GUARD: free={free}, needed={need}, reserve={RESERVE}; no automatic precision reduction")
 return free
def stat(p):
 s=Path(p).lstat();return dict(bytes=s.st_size,inode=s.st_ino,mtime_ns=s.st_mtime_ns,mode=s.st_mode)
def unchanged(p,s):return stat(p)==s
def jobs_guard():
 out=subprocess.check_output(["squeue","-h","-u","hanyt22","-o","%i|%j|%T|%N"],text=True)
 allowed={"C5r_smoke","EGO_storage"}
 unknown=[l for l in out.splitlines() if l.split("|")[1] not in allowed]
 if unknown:raise RuntimeError("NEW_JOBS_REQUIRE_DEPENDENCY_AUDIT: "+repr(unknown))
 return out
def status(phase,**kw):
 save(AUDIT/"status.json",dict(phase=phase,updated_utc=now(),free_bytes=shutil.disk_usage(ROOT).free,**kw))
 log(phase,**kw)
