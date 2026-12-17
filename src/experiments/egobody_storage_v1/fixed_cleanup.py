"""Fixed-manifest cleanup authorized explicitly by user after copy-only review.
Never discovers new deletion targets. All backups AND all legacy replacements
must verify before the first real source unlink. Safe to resume using journals.
"""
from .common import ROOT,AUDIT,EOS,DATA,RESERVE,now,save,read,sha,space,log
from .copy_only import verify_tar
from .chunked_zip import verify_index
from .feature_codec import CAMERAS,encode,decode
from pathlib import Path
import os,sys,fcntl,json,hashlib,subprocess,tarfile,io,uuid,shutil,time,traceback,stat
import numpy as np
PLAN_SHA="ff8c09b6b0bc0542a930713fba3b0bfd58c5765da309aad554c445429913294b"
S=AUDIT/"fixed_cleanup"
def status(phase,**kw):
 save(S/"status.json",dict(phase=phase,updated_utc=now(),free_bytes=shutil.disk_usage(ROOT).free,**kw));log(phase,**kw)
def metadata(p):
 x=p.lstat()
 assert stat.S_ISREG(x.st_mode) and not p.is_symlink(),str(p)
 return dict(bytes=x.st_size,inode=x.st_ino,mtime_ns=x.st_mtime_ns)
def guard():
 jobs=subprocess.check_output(["squeue","-h","-u","hanyt22","-o","%i|%j|%T|%N"],text=True)
 allowed={"17110","17128",os.environ.get("SLURM_JOB_ID","")}
 resume=AUDIT/"copy_resume_submission.json"
 if resume.exists():allowed.add(str(read(resume)["job_id"]))
 current=AUDIT/"continuation/current_jobs.json"
 if current.exists():
  state=read(current);allowed.add(str(state["copy_job_id"]))
 unexpected=[j for j in jobs.splitlines() if j.split("|")[0] not in allowed]
 if unexpected:raise RuntimeError("New jobs require dependency audit; sources retained: "+repr(unexpected))
 return jobs
def authorize():
 assert sha(AUDIT/"fixed_copy_plan.json")==PLAN_SHA
 auth=read(AUDIT/"user_cleanup_authorization.json")
 assert auth["fixed_plan_sha256"]==PLAN_SHA and auth["explicit_user_confirmation"] is True
 assert sha(AUDIT/"cleanup_proposal.json")==auth["cleanup_proposal_sha256"]
 assert auth["user_message"]=="备份和替代归档全部校验通过后，按这份固定清单清理，保留活跃任务依赖及所有非候选数据。"
 plan=read(AUDIT/"fixed_copy_plan.json");proposal=read(AUDIT/"cleanup_proposal.json")
 assert len(plan["experiments"])==33 and len(plan["original_zips"])==25
 assert sum(len(g["deletion_proposal"]) for g in plan["experiments"])==363700
 assert sum(g["deletion_bytes"] for g in plan["experiments"])==42508167990
 assert len(proposal["legacy_archives"])==118 and proposal["candidate_files"]==103518
 targets=[];checked_parents=set()
 for g in plan["experiments"]:
  assert g["name"] not in plan["protected"]
  unit=ROOT/"outputs"/g["name"]
  for x in g["deletion_proposal"]:
   p=Path(x["path"]);assert unit in p.parents and p.is_absolute()
   if p.parent not in checked_parents:
    assert p.parent.resolve()==p.parent,"redirected source parent "+str(p.parent)
    checked_parents.add(p.parent)
   targets.append(str(p))
 assert len(targets)==len(set(targets))
 return plan,proposal
def bytes_member(tf,name,data,expected):
 t=tarfile.TarInfo(name);t.size=len(data);t.mode=0o644
 tf.addfile(t,io.BytesIO(data));expected[name]=dict(bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
def replace_legacy(spec):
 rec=spec["recording"];record=S/"replacements"/(rec+".json")
 if record.exists() and read(record).get("status")=="verified":
  s=read(record);assert Path(s["destination"]).stat().st_size==s["verification"]["bytes"];return s
 src=Path(spec["archive"]);assert src.is_file() and src.stat().st_size==spec["bytes"]
 packed=read(ROOT/"outputs/_storage_audit/nas_to_eos_20261030/full_archive/manifests"/(rec+".json"))
 assert packed["archive_sha256"]==spec["sha256"]
 orig=packed["expected_members"]
 drop={x["member"]:x for x in spec["dropped_candidate_members"]}
 assert set(drop)=={k for k in orig if k.startswith("candidates/")}
 for k,x in drop.items():assert x["sha256"]==orig[k]["sha256"] and x["bytes"]==orig[k]["bytes"]
 status("checking_legacy_source",recording=rec)
 assert sha(src)==spec["sha256"],"Legacy source SHA mismatch"
 dst=EOS/"egobody_legacy_without_candidates"/(rec+"."+uuid.uuid4().hex[:8]+".tar.zst");dst.parent.mkdir(parents=True,exist_ok=True)
 expected={};seen=set();dropped=0
 inp=subprocess.Popen(["zstd","-q","-d","-c",str(src)],stdout=subprocess.PIPE)
 with dst.open("xb") as out:
  cp=subprocess.Popen(["zstd","-q","-3","-T2","-c"],stdin=subprocess.PIPE,stdout=out)
  try:
   with tarfile.open(fileobj=inp.stdout,mode="r|") as old,tarfile.open(fileobj=cp.stdin,mode="w|",format=tarfile.PAX_FORMAT) as new:
    for m in old:
     assert m.isfile() and m.name in orig and m.name not in seen,m.name
     b=old.extractfile(m).read();e=orig[m.name]
     assert len(b)==e["bytes"] and hashlib.sha256(b).hexdigest()==e["sha256"]
     seen.add(m.name)
     if m.name in drop:dropped+=1;continue
     bytes_member(new,m.name,b,expected)
    assert seen==set(orig) and dropped==len(drop)
    while inp.stdout.read(8*2**20):pass
    assert inp.wait()==0
    note=dict(policy="Remove ONLY explicitly listed candidates/ payloads; ALL other members preserved byte-for-byte, including unused Pi3X and metadata.",old_archive=str(src),old_sha256=spec["sha256"],dropped_files=len(drop),dropped_bytes=sum(v["bytes"] for v in drop.values()),old_MANIFEST_is_historical=True)
    bytes_member(new,"RETENTION_20261101.json",json.dumps(note,ensure_ascii=False,indent=2).encode(),expected)
   cp.stdin.close();assert cp.wait()==0
  finally:
   if inp.poll() is None:inp.kill();inp.wait()
   if cp.poll() is None:cp.kill();cp.wait()
 status("verifying_legacy_replacement",recording=rec)
 v=verify_tar(dst,expected)
 s=dict(status="verified",recording=rec,source=str(src),source_sha256=spec["sha256"],source_bytes=spec["bytes"],destination=str(dst),verification=v,expected_members=expected,dropped_files=len(drop),retained_original_members=len(orig)-len(drop),created_utc=now())
 save(record,s);return s
def verify_all_copy_records(plan):
 complete=read(AUDIT/"copy_completed.json")
 assert complete["status"]=="verified_sources_retained" and complete["source_cleanup_enabled"] is False
 records={}
 for name in ["source_snapshot"]+[g["name"] for g in plan["experiments"]]+[Path(z["path"]).name for z in plan["original_zips"]]:
  p=AUDIT/"copy_records"/(name+".json");c=read(p);assert c["status"]=="verified"
  dest=Path(c["destination"])
  if c.get("format")=="chunked-zip-v1":
   assert sha(dest)==c["index_sha256"]
   idx=read(dest)
   assert idx["bytes"]==c["bytes"] and idx["sha256"]==c["sha256"]
   status("rechecking_chunked_zip",unit=name,parts=len(idx["parts"]))
   verify_index(idx);records[name]=c;continue
  if "verification" in c:v=c["verification"];size=v["bytes"];digest=v["sha256"]
  else:size=c["bytes"];digest=c["sha256"]
  assert dest.is_file() and dest.stat().st_size==size
  status("rechecking_verified_backup",unit=name)
  assert sha(dest)==digest,"Backup changed: "+str(dest)
  records[name]=c
 return records
def gate_all(plan,proposal,replacements,records):
 """Validate every approved source and every backup before enabling any cleanup."""
 if (S/"all_verified_gate.json").exists():
  g=read(S/"all_verified_gate.json");assert g["plan_sha256"]==PLAN_SHA;return
 guard();status("checking_all_fixed_sources_before_cleanup")
 n=0
 for group in plan["experiments"]:
  c=records[group["name"]]
  for x in group["deletion_proposal"]:
   p=Path(x["path"]);assert metadata(p)=={k:x[k] for k in ("bytes","inode","mtime_ns")},str(p)
   e=c["members"][str(p.relative_to(ROOT))]
   assert e["bytes"]==x["bytes"] and tuple(e["source_stat"])==(x["bytes"],x["inode"],x["mtime_ns"])
   assert sha(p)==e["sha256"],str(p)
   n+=1
   if n%10000==0:status("checking_all_fixed_sources_before_cleanup",files=n,total=363700)
 for x in plan["original_zips"]:
  p=Path(x["path"]);c=records[p.name]
  assert metadata(p)=={k:x[k] for k in ("bytes","inode","mtime_ns")}
  assert c["bytes"]==x["bytes"] and sha(p)==c["sha256"],str(p)
 for x,c in zip(proposal["legacy_archives"],replacements):
  assert x["recording"]==c["recording"]
  assert Path(c["destination"]).stat().st_size==c["verification"]["bytes"]
  # All original bytes were hashed in replacement construction. Recheck compressed objects here.
  assert sha(Path(c["destination"]))==c["verification"]["sha256"]
  assert sha(Path(x["archive"]))==x["sha256"]
 index=dict(status="complete_verified",plan_sha256=PLAN_SHA,retention="all non-candidate original bytes retained; candidates removed only under explicit user approval",archives=[{k:v for k,v in x.items() if k!="expected_members"} for x in replacements],utc=now())
 dest=EOS/"egobody_legacy_without_candidates/INDEX.json";raw=json.dumps(index,ensure_ascii=False,indent=2).encode()
 if dest.exists():assert read(dest)["plan_sha256"]==PLAN_SHA
 else:
  with dest.open("xb") as f:f.write(raw)
  assert dest.read_bytes()==raw
 save(S/"replacement_index.json",index)
 save(S/"all_verified_gate.json",dict(status="passed",plan_sha256=PLAN_SHA,all_backup_hashes_passed=True,all_118_replacements_member_hashes_passed=True,all_non_candidate_members_preserved=True,experiment_source_files=n,zip_source_files=25,utc=now()))
def clean_fixed(plan,proposal,replacements,records):
 assert read(S/"all_verified_gate.json")["status"]=="passed"
 guard();status("cleaning_explicit_fixed_list")
 journal=S/"deleted.jsonl";done={}
 if journal.exists():
  with journal.open() as f:
   for l in f:
    if l.strip():
     x=json.loads(l);done[x["path"]]=x
 # Publish current restore pointer while both sets still exist.
 ptr=ROOT/"data/egobody_pi3x_siglip2_archive/ARCHIVE_LOCATION.json"
 if not (S/"ARCHIVE_LOCATION.before.json").exists():shutil.copy2(ptr,S/"ARCHIVE_LOCATION.before.json")
 o=read(ptr);o.update(status="verified_replacement_cleanup_in_progress",authoritative_archive_index=str(EOS/"egobody_legacy_without_candidates/INDEX.json"),destination=str(EOS/"egobody_legacy_without_candidates"),Pi3X="cold retained, not used in new dataset",legacy_candidate_policy="fixed approved candidate payloads omitted from replacement; original objects removed after full verification",updated_utc=now());save(ptr,o)
 count=0
 with journal.open("a") as f:
  def entry(x):
   f.write(json.dumps(x,ensure_ascii=False)+"\n");f.flush();os.fsync(f.fileno());done[x["path"]]=x
  for g in plan["experiments"]:
   guard();c=records[g["name"]]
   for x in g["deletion_proposal"]:
    p=Path(x["path"]);key=str(p)
    if key in done:assert not p.exists();continue
    if p.exists():
     assert metadata(p)=={k:x[k] for k in ("bytes","inode","mtime_ns")}
     # Source hashes passed globally; detect any post-gate modification via inode/size/mtime.
     p.unlink()
    else:raise RuntimeError("Unjournaled missing source; manual audit required: "+key)
    entry(dict(path=key,kind="experiment",bytes=x["bytes"],backup=c["destination"],member=str(p.relative_to(ROOT)),utc=now()))
    count+=1
    if count%5000==0:status("cleaning_fixed_experiment_files",this_run=count);guard()
  for x in plan["original_zips"]:
   guard();p=Path(x["path"]);key=str(p);c=records[p.name];dest=Path(c["destination"])
   descriptor=p.with_name(p.name+".archive.json")
   if c.get("format")=="chunked-zip-v1":
    note=dict(format="chunked-zip-v1",index=str(dest),index_sha256=c["index_sha256"],original_bytes=c["bytes"],original_sha256=c["sha256"],reader="experiments.egobody_storage_v1.chunked_zip.open_zip_source",local_zip_removed=True)
    if key in done:
     assert not p.exists() and read(descriptor)==note
     continue
    # Persist verified restore pointer before removing the exact authorized ZIP.
    if descriptor.exists():assert read(descriptor)==note
    else:save(descriptor,note)
    assert sha(dest)==c["index_sha256"]
    if p.exists():
     assert metadata(p)=={k:x[k] for k in ("bytes","inode","mtime_ns")}
     p.unlink()
    entry(dict(path=key,kind="original_zip",bytes=x["bytes"],backup=str(dest),restore_descriptor=str(descriptor),compatibility_link=False,utc=now()))
   else:
    if key in done:
     assert p.is_symlink() and p.resolve()==dest.resolve();continue
    if p.is_symlink():assert p.resolve()==dest.resolve()
    else:
     if p.exists():
      assert metadata(p)=={k:x[k] for k in ("bytes","inode","mtime_ns")}
      p.unlink()
     p.symlink_to(dest)
    entry(dict(path=key,kind="original_zip",bytes=x["bytes"],backup=str(dest),compatibility_link=True,utc=now()))
  for x,c in zip(proposal["legacy_archives"],replacements):
   guard();p=Path(x["archive"]);key=str(p)
   if key in done:assert not p.exists();continue
   if p.exists():
    assert p.stat().st_size==x["bytes"]
    assert Path(c["destination"]).stat().st_size==c["verification"]["bytes"]
    p.unlink()
   else:raise RuntimeError("Unjournaled missing old archive; audit required: "+key)
   entry(dict(path=key,kind="superseded_legacy_archive",bytes=x["bytes"],replacement=c["destination"],utc=now()))
 o=read(ptr);o.update(status="verified_replacement_old_candidates_removed",current_semantic_directory=str(DATA/"siglip2"),source_cleanup_audit=str(S/"completed_cleanup.json"),updated_utc=now());save(ptr,o)
 for g in plan["experiments"]:
  assert all(not Path(x["path"]).exists() for x in g["deletion_proposal"])
 for x in plan["original_zips"]:
  p=Path(x["path"]);c=records[p.name]
  if c.get("format")=="chunked-zip-v1":assert not p.exists() and p.with_name(p.name+".archive.json").exists()
  else:assert p.is_symlink()
 summary=dict(status="complete",plan_sha256=PLAN_SHA,experiment_files=sum(x["kind"]=="experiment" for x in done.values()),zip_files=sum(x["kind"]=="original_zip" for x in done.values()),old_archives=sum(x["kind"]=="superseded_legacy_archive" for x in done.values()),project_bytes_freed=sum(x["bytes"] for x in done.values() if x["kind"]!="superseded_legacy_archive"),candidate_payload_files=proposal["candidate_files"],all_non_candidate_members_preserved=True,utc=now())
 save(S/"completed_cleanup.json",summary)
 # Historical old INDEX remains untouched; explicit supersession pointer prevents mistaken use.
 marker=Path(proposal["legacy_archives"][0]["archive"]).parent/"SUPERSEDED_20261101.json"
 if not marker.exists():
  b=json.dumps(dict(current_index=str(EOS/"egobody_legacy_without_candidates/INDEX.json"),reason="118 verified objects replaced without old candidate payloads; old INDEX is historical",utc=now()),indent=2).encode()
  with marker.open("xb") as f:f.write(b)
  assert marker.read_bytes()==b
 status("fixed_cleanup_complete",**summary)
def restore_semantics(rows,replacements):
 wanted={f'EgoBody_{x["recording"]}_{x["frame"]}':x for x in rows};restored=[]
 from .dataset import semantic_path
 for i,s in enumerate(replacements):
  rec=s["recording"];record=S/"semantic_restore"/(rec+".json")
  if record.exists():
   old=read(record)
   if old.get("status")=="complete":
    for x in old["features"]:assert Path(x["path"]).stat().st_size==x["bytes"]
    restored+=old["features"];continue
  status("restoring_lossless_semantics",recording=rec,index=i,total=len(replacements));space(2**30)
  proc=subprocess.Popen(["zstd","-q","-d","-c",s["destination"]],stdout=subprocess.PIPE);features=[];seen=set()
  try:
   with tarfile.open(fileobj=proc.stdout,mode="r|") as tf:
    for m in tf:
     p=Path(m.name)
     if p.name!="semantic.npy" or p.parent.name not in wanted:continue
     b=tf.extractfile(m).read();e=s["expected_members"][m.name]
     assert hashlib.sha256(b).hexdigest()==e["sha256"]
     row=wanted[p.parent.name];x=np.load(io.BytesIO(b),allow_pickle=False)
     slots=[CAMERAS.index(c) for c in row["exo_rgb_members"] if np.any(x[CAMERAS.index(c)].view(np.uint8))]
     payload=encode(x,slots);y,h=decode(payload);assert x[slots].tobytes()==y[slots].tobytes()
     dest=semantic_path(row);dest.parent.mkdir(parents=True,exist_ok=True);space(len(payload)+2**30)
     if dest.exists():assert dest.read_bytes()==payload
     else:
      tmp=dest.with_name(dest.name+".partial");tmp.write_bytes(payload);assert decode(tmp.read_bytes())[1]==h;tmp.replace(dest)
     features.append(dict(sample_id=row["sample_id"],path=str(dest),bytes=len(payload),slots=slots,complete=set(slots)>={CAMERAS.index(c) for c in row["exo_rgb_members"]},source_sha256=e["sha256"],sha256=hashlib.sha256(payload).hexdigest()))
   while proc.stdout.read(8*2**20):pass
   assert proc.wait()==0
  finally:
   if proc.poll() is None:proc.kill();proc.wait()
  save(record,dict(status="complete",recording=rec,features=features,utc=now()));restored+=features
 avail={x["sample_id"]:x for x in restored}
 missing=[dict(sample_id=x["sample_id"],recording=x["recording"],frame=x["frame"],required_cameras=list(x["exo_rgb_members"]),reason="missing_features" if x["sample_id"] not in avail else "missing_views") for x in rows if x["sample_id"] not in avail or not avail[x["sample_id"]]["complete"]]
 p=S/"missing_siglip2.jsonl"
 with p.open("w") as f:
  for x in missing:f.write(json.dumps(x)+"\n")
 estimate=sum(len(x["exo_rgb_members"]) for x in rows)*1152*24*32*2*.854
 current=sum(x["bytes"] for x in restored);free=shutil.disk_usage(ROOT).free
 ready=dict(status="rgbd_ready_existing_semantics_restored_full_generation_pending",samples=len(rows),local_rgbd=True,local_calibration=True,local_device_PV_metadata=True,local_GT=True,point_cloud="all valid measured-depth pixels reconstructed locally on demand; no sampling",Pi3X=False,semantic_ready=sum(x["complete"] for x in restored),semantic_missing=len(missing),semantic_bytes=current,missing_list=str(p),full_semantic_estimate_bytes=estimate,additional_estimate_bytes=max(0,estimate-current),free_bytes=free,reserve_bytes=RESERVE,full_generation_capacity_sufficient=free-RESERVE>=estimate-current,utc=now())
 save(DATA/"READINESS.json",ready);save(S/"data_preparation_complete.json",ready);return ready
def main():
 S.mkdir(parents=True,exist_ok=True);lock=(S/"run.lock").open("w");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 save(S/"allocation.json",dict(job_id=os.environ.get("SLURM_JOB_ID"),node=os.environ.get("SLURMD_NODENAME"),cpus=os.environ.get("SLURM_CPUS_PER_TASK"),gpus=0,started_utc=now()))
 try:
  plan,proposal=authorize();guard();space()
  assert read(AUDIT/"copy_completed.json")["status"]=="verified_sources_retained"
  replacements=[]
  for i,x in enumerate(proposal["legacy_archives"]):
   guard();status("replacement_phase",index=i,total=118)
   replacements.append(replace_legacy(x))
  records=verify_all_copy_records(plan)
  gate_all(plan,proposal,replacements,records)
  clean_fixed(plan,proposal,replacements,records)
  # Reuse only non-destructive data extraction helpers, never run.py's disabled automatic cleanup.
  from .data_prepare import prepare_metadata,local_rgbd
  rows=prepare_metadata();local_rgbd(rows)
  readiness=restore_semantics(rows,replacements)
  status("complete_existing_data_preparation",readiness=readiness,missing_feature_generation_not_started=True)
 except BaseException as e:
  save(S/"failed.json",dict(error=repr(e),traceback=traceback.format_exc(),utc=now(),sources_removed_only_if_global_gate_passed=(S/"all_verified_gate.json").exists()))
  status("stopped",error=repr(e));raise
if __name__=="__main__":main()
