"""COPY AND VERIFY ONLY. Never unlinks, renames, replaces or deletes any source."""
from pathlib import Path
import os,json,hashlib,datetime,subprocess,tarfile,io,uuid,fcntl,traceback,sys,shutil
R=Path("/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project")
A=R/"outputs/_storage_audit/egobody_storage_20261101"
E=Path("/mnt/eos/users/hanyt22/3DCVGTE/storage_20261101")
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def save(p,x):
 p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+".tmp");t.write_text(json.dumps(x,ensure_ascii=False,indent=2)+"\n");t.replace(p)
def read(p):return json.loads(p.read_text())
def log(stage,**kw):
 s=dict(stage=stage,utc=now(),source_cleanup_enabled=False,**kw);save(A/"copy_status.json",s);print(json.dumps(s,ensure_ascii=False),flush=True)
def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(8*2**20),b""):h.update(b)
 return h.hexdigest()
def stat(p):
 s=p.lstat();return (s.st_size,s.st_ino,s.st_mtime_ns)
def listing(p):
 out=[]
 for cur,dirs,files in os.walk(p,followlinks=False):
  for n in list(dirs):
   q=Path(cur)/n
   if q.is_symlink():out.append(q);dirs.remove(n)
  out.extend(Path(cur)/n for n in files)
 return sorted(out)
class Reader:
 def __init__(self,f):self.f=f;self.h=hashlib.sha256()
 def read(self,n=-1):
  b=self.f.read(n);self.h.update(b);return b
def verify_tar(p,expected):
 compressed_sha=sha(p);proc=subprocess.Popen(["zstd","-q","-d","-c",str(p)],stdout=subprocess.PIPE);seen=set()
 try:
  with tarfile.open(fileobj=proc.stdout,mode="r|") as tf:
   for m in tf:
    assert m.name in expected and m.name not in seen,m.name
    x=expected[m.name]
    if m.issym():assert x.get("link")==m.linkname
    else:
     assert m.isfile() and m.size==x["bytes"]
     f=tf.extractfile(m);h=hashlib.sha256()
     for b in iter(lambda:f.read(8*2**20),b""):h.update(b)
     assert h.hexdigest()==x["sha256"],m.name
    seen.add(m.name)
  while proc.stdout.read(8*2**20):pass
  assert proc.wait()==0 and seen==set(expected)
 finally:
  if proc.poll() is None:proc.kill();proc.wait()
 return dict(sha256=compressed_sha,bytes=p.stat().st_size,members=len(seen),utc=now())
def pack(name,paths):
 record=A/"copy_records"/(name+".json")
 if record.exists() and read(record).get("status")=="verified":
  x=read(record);assert Path(x["destination"]).stat().st_size==x["verification"]["bytes"];return x
 target=E/"experiment_snapshots"/(name+"."+uuid.uuid4().hex[:8]+".tar.zst");target.parent.mkdir(parents=True,exist_ok=True)
 expected={};log("copy_experiment",name=name,files=len(paths))
 with target.open("xb") as output:
  proc=subprocess.Popen(["zstd","-q","-3","-T2","-c"],stdin=subprocess.PIPE,stdout=output)
  try:
   with tarfile.open(fileobj=proc.stdin,mode="w|",format=tarfile.PAX_FORMAT) as tf:
    for i,p in enumerate(paths):
     s=stat(p);rel=str(p.relative_to(R));t=tarfile.TarInfo(rel)
     if p.is_symlink():
      t.type=tarfile.SYMTYPE;t.linkname=os.readlink(p);tf.addfile(t);expected[rel]=dict(link=t.linkname)
     else:
      t.size=s[0];t.mtime=s[2]/1e9;t.mode=p.stat().st_mode&0o777
      with p.open("rb") as f:h=Reader(f);tf.addfile(t,h)
      assert stat(p)==s,"source changed during snapshot "+str(p)
      expected[rel]=dict(bytes=s[0],sha256=h.h.hexdigest(),source_stat=s)
     if i and i%5000==0:log("copy_experiment",name=name,done=i,total=len(paths))
    b=json.dumps(expected,ensure_ascii=False).encode();t=tarfile.TarInfo("SNAPSHOT_MANIFEST.json");t.size=len(b);tf.addfile(t,io.BytesIO(b))
    expected[t.name]=dict(bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
   proc.stdin.close();assert proc.wait()==0
  finally:
   if proc.poll() is None:proc.kill();proc.wait()
 log("verify_experiment",name=name)
 v=verify_tar(target,expected)
 x=dict(status="verified",unit=name,destination=str(target),verification=v,source_untouched=True,members=expected,utc=now())
 save(record,x);return x
def checked_part(path,size,expected,attempts=3):
 import time
 errors=[]
 for attempt in range(attempts):
  try:
   observed_size=path.stat().st_size
   observed_sha=sha(path) if observed_size==size else None
   if observed_size==size and observed_sha==expected:return
   errors.append(dict(attempt=attempt+1,bytes=observed_size,sha256=observed_sha))
  except OSError as e:errors.append(dict(attempt=attempt+1,error=repr(e)))
  log("chunk_readback_retry",path=str(path),expected_bytes=size,expected_sha256=expected,observations=errors)
  if attempt+1<attempts:time.sleep(5)
 raise RuntimeError("CHUNK_READBACK_FAILED "+json.dumps(dict(path=str(path),expected_bytes=size,expected_sha256=expected,observations=errors)))
def copy_zip(x):
 from .chunked_zip import verify_index
 src=Path(x["path"]);record=A/"copy_records"/(src.name+".json")
 if record.exists() and read(record).get("status")=="verified":
  o=read(record)
  if o.get("format")=="chunked-zip-v1":
   index=read(Path(o["destination"]))
   assert all(Path(p["path"]).stat().st_size==p["bytes"] for p in index["parts"])
  else:assert Path(o["destination"]).stat().st_size==o["bytes"]
  return o
 identity=(x["bytes"],x["inode"],x["mtime_ns"])
 assert not src.is_symlink() and stat(src)==identity
 work=A/"chunk_uploads"/(src.name+".json")
 if work.exists():
  state=read(work);assert state["source_stat"]==x
 else:
  destdir=E/"egobody_original_zips"/(src.name+".parts."+uuid.uuid4().hex[:8]);destdir.mkdir(parents=True)
  state=dict(source_stat=x,directory=str(destdir),parts=[],chunk_bytes=8*2**30);save(work,state)
 parts=state["parts"];offset=0;whole=hashlib.sha256()
 log("copy_original_zip_chunks",name=src.name,bytes=x["bytes"],verified_chunks=len(parts))
 with src.open("rb") as f:
  number=0
  while offset<x["bytes"]:
   size=min(state["chunk_bytes"],x["bytes"]-offset)
   sub=hashlib.sha256();f.seek(offset);remaining=size
   while remaining:
    b=f.read(min(8*2**20,remaining));assert b
    sub.update(b);whole.update(b);remaining-=len(b)
   expected=sub.hexdigest()
   assert stat(src)==identity,"Source changed"
   part=parts[number] if number<len(parts) else None
   healthy=False
   if part is not None:
    assert part["offset"]==offset and part["bytes"]==size
    assert part["sha256"]==expected,"Source differs from recorded chunk"
    try:checked_part(Path(part["path"]),size,expected);healthy=True
    except (OSError,RuntimeError) as e:
     state.setdefault("superseded_bad_parts",[]).append(dict(part=part,reason=str(e),utc=now()))
     save(work,state)
   if not healthy:
    # Unique objects on every attempt; failed objects are retained for audit, never accepted.
    for attempt in range(1,6):
     path=Path(state["directory"])/(f"part-{number:05d}."+uuid.uuid4().hex[:8]+".bin")
     try:
      log("write_zip_chunk",name=src.name,chunk=number,attempt=attempt,offset=offset,bytes=size,path=str(path))
      f.seek(offset);remaining=size;written_hash=hashlib.sha256()
      with path.open("xb") as g:
       while remaining:
        b=f.read(min(8*2**20,remaining));assert b
        n=g.write(b);assert n==len(b),"Short EOS write"
        written_hash.update(b);remaining-=len(b)
       g.flush()
      assert stat(src)==identity and written_hash.hexdigest()==expected,"Source changed during retry"
      checked_part(path,size,expected)
      part=dict(path=str(path),offset=offset,bytes=size,sha256=expected)
      break
     except (OSError,RuntimeError) as e:
      state.setdefault("failed_attempts",[]).append(dict(chunk=number,path=str(path),error=repr(e),utc=now()))
      save(work,state);log("chunk_upload_retry",name=src.name,chunk=number,attempt=attempt,error=repr(e))
      if attempt==5:raise
    if number<len(parts):parts[number]=part
    else:parts.append(part)
    save(work,state)
   offset+=size;number+=1
   log("verified_zip_chunk",name=src.name,verified_bytes=offset,total_bytes=x["bytes"],chunks=number)
 assert stat(src)==identity
 index=dict(format="chunked-zip-v1",original_name=src.name,bytes=x["bytes"],sha256=whole.hexdigest(),parts=parts,source_stat=x)
 verify_index(index)
 raw=json.dumps(index,ensure_ascii=False,indent=2).encode()
 dest=Path(state["directory"])/"INDEX.json"
 if dest.exists() and dest.read_bytes()!=raw:dest=dest.with_name("INDEX."+uuid.uuid4().hex[:8]+".json")
 if not dest.exists():
  with dest.open("xb") as g:g.write(raw)
 assert dest.read_bytes()==raw
 o=dict(status="verified",format="chunked-zip-v1",source=str(src),destination=str(dest),index_sha256=hashlib.sha256(raw).hexdigest(),bytes=x["bytes"],sha256=whole.hexdigest(),source_stat=x,source_untouched=True,utc=now())
 save(record,o);return o

def main():
 A.mkdir(parents=True,exist_ok=True);lock=(A/"copy.lock").open("w");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 planpath=A/"fixed_copy_plan.json";assert sha(planpath)==sys.argv[1],"Fixed plan changed"
 plan=read(planpath)
 save(A/"copy_allocation.json",dict(job_id=os.environ.get("SLURM_JOB_ID"),node=os.environ.get("SLURMD_NODENAME"),gpus=0,cpus=os.environ.get("SLURM_CPUS_PER_TASK"),started_utc=now(),source_cleanup_enabled=False,plan_sha256=sys.argv[1]))
 try:
  paths=[]
  for p in plan["source_snapshot_dirs"]:paths+=listing(Path(p))
  paths+=[R/"AGENTS.md"]
  records=[pack("source_snapshot",paths)]
  for group in plan["experiments"]:records.append(pack(group["name"],listing(Path(group["snapshot_root"]))))
  for x in sorted(plan["original_zips"],key=lambda x:-x["bytes"]):records.append(copy_zip(x))
  summary=dict(status="verified_sources_retained",source_cleanup_enabled=False,utc=now(),records=[{k:v for k,v in x.items() if k!="members"} for x in records])
  save(A/"copy_completed.json",summary)
  p=E/"COPY_INDEX.json"
  if not p.exists():
   b=json.dumps(summary,ensure_ascii=False,indent=2).encode()
   with p.open("xb") as f:f.write(b)
   assert p.read_bytes()==b
  log("copy_complete_sources_retained",records=len(records),completion=str(A/"copy_completed.json"))
 except BaseException as e:
  save(A/"copy_failed.json",dict(error=repr(e),traceback=traceback.format_exc(),utc=now(),all_sources_retained=True));log("copy_failed_sources_retained",error=repr(e));raise
if __name__=="__main__":main()
