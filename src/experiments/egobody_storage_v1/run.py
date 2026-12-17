"""Authorized 2026-11-01 migration. Never deletes a source without verified replacement."""
from .common import *
from .feature_codec import encode,decode,CAMERAS
import io,tarfile,uuid,stat as statmod,zipfile,zlib,gzip,sys,traceback,collections
import numpy as np
PROTECTED={"c0500_ray_v1","gfie_c0400_v1","encoder_features_v1","mvgt_preprocessed_full_v2","surface_sampling_gt_pi3x","mvgt_factorial_v1","direction_swap_v1","egobody_surface_official_v1","egobody_full_gt_20261021","egobody_device_gt_20261027","_reporting","_storage_audit"}
BIN_EXT={".pt",".pth",".ckpt",".safetensors",".npy",".npz",".pkl",".h5",".hdf5"}
class HashReader:
 def __init__(self,f):self.f=f;self.h=hashlib.sha256()
 def read(self,n=-1):
  b=self.f.read(n);self.h.update(b);return b
def archive_verify(path,expected):
 digest=sha(path);p=subprocess.Popen(["zstd","-q","-d","-c",str(path)],stdout=subprocess.PIPE)
 seen=set()
 try:
  with tarfile.open(fileobj=p.stdout,mode="r|") as tf:
   for m in tf:
    assert m.name in expected and m.name not in seen,m.name
    e=expected[m.name]
    if m.issym():assert e.get("link")==m.linkname
    else:
     assert m.isfile() and m.size==e["bytes"],m.name
     h=hashlib.sha256();f=tf.extractfile(m)
     for b in iter(lambda:f.read(8*2**20),b""):h.update(b)
     assert h.hexdigest()==e["sha256"],m.name
    seen.add(m.name)
  while p.stdout.read(8*2**20):pass
  assert p.wait()==0 and seen==set(expected)
 finally:
  if p.poll() is None:p.kill();p.wait()
 return dict(sha256=digest,bytes=path.stat().st_size,members=len(seen),verified_utc=now())
def add_bytes(tf,name,b,expected):
 t=tarfile.TarInfo(name);t.size=len(b);t.mode=0o644
 tf.addfile(t,io.BytesIO(b));expected[name]=dict(bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
def files_under(p):
 if p.is_file() or p.is_symlink():return [p]
 out=[]
 for cur,dirs,files in os.walk(p,followlinks=False):
  for d in list(dirs):
   dp=Path(cur)/d
   if dp.is_symlink():out.append(dp);dirs.remove(d)
  out.extend(Path(cur)/n for n in files)
 return sorted(out)
def snapshot(unit,paths,cleanup=False):
 key=hashlib.sha256(unit.encode()).hexdigest()[:20]
 rec=AUDIT/"experiment_archives"/(key+".json")
 if rec.exists():
  prior=read(rec)
  if prior.get("status")=="complete":return prior
  if prior.get("status")=="verified":
   # Resume cleanup of this exact verified archive, never build a truncated replacement.
   assert Path(prior["destination"]).stat().st_size==prior["verification"]["bytes"]
   assert sha(prior["destination"])==prior["verification"]["sha256"]
   jobs_guard();deleted=[]
   for f in prior["sources"]:
    path=Path(f["path"])
    if not cleanup or path.suffix.lower() not in BIN_EXT:continue
    if path.exists():
     assert unchanged(path,f["stat"]) and sha(path)==f["sha256"]
     path.unlink()
    deleted.append(dict(path=str(path),bytes=f["stat"]["bytes"],sha256=f["sha256"]))
   prior.update(status="complete",deleted=deleted,freed_bytes=sum(x["bytes"] for x in deleted),completed_utc=now())
   save(rec,prior);return prior
 jobs_guard();space()
 expected={};sources=[]
 dest=EOS/"experiments"/(key+"."+uuid.uuid4().hex[:8]+".tar.zst")
 dest.parent.mkdir(parents=True,exist_ok=True)
 with dest.open("xb") as out:
  p=subprocess.Popen(["zstd","-q","-3","-T2","-c"],stdin=subprocess.PIPE,stdout=out)
  try:
   with tarfile.open(fileobj=p.stdin,mode="w|",format=tarfile.PAX_FORMAT) as tf:
    for f in paths:
     rel=str(f.relative_to(ROOT));s=stat(f)
     if f.is_symlink():
      link=os.readlink(f);t=tarfile.TarInfo(rel);t.type=tarfile.SYMTYPE;t.linkname=link;tf.addfile(t)
      expected[rel]=dict(link=link);continue
     assert statmod.S_ISREG(s["mode"]),str(f)
     t=tarfile.TarInfo(rel);t.size=s["bytes"];t.mode=s["mode"]&0o777;t.mtime=s["mtime_ns"]/1e9
     with f.open("rb") as inp:
      h=HashReader(inp);tf.addfile(t,h)
     assert unchanged(f,s),"changed while packing "+str(f)
     expected[rel]=dict(bytes=s["bytes"],sha256=h.h.hexdigest())
     sources.append(dict(path=str(f),stat=s,sha256=h.h.hexdigest()))
    add_bytes(tf,"ARCHIVE_MANIFEST.json",json.dumps(dict(unit=unit,files=expected),ensure_ascii=False).encode(),expected)
   p.stdin.close()
   assert p.wait()==0
  finally:
   if p.poll() is None:p.kill();p.wait()
 verification=archive_verify(dest,expected)
 state=dict(status="verified",unit=unit,destination=str(dest),verification=verification,sources=sources)
 save(rec,state)
 jobs_guard()
 deleted=[]
 if cleanup:
  for f in sources:
   path=Path(f["path"])
   if path.suffix.lower() not in BIN_EXT:continue
   assert unchanged(path,f["stat"]) and sha(path)==f["sha256"],"changed before removal "+str(path)
   path.unlink();deleted.append(dict(path=str(path),bytes=f["stat"]["bytes"],sha256=f["sha256"]))
 state.update(status="complete",deleted=deleted,freed_bytes=sum(x["bytes"] for x in deleted),completed_utc=now())
 save(rec,state);log("experiment_archived",unit=unit,freed_GiB=state["freed_bytes"]/2**30)
 return state
def experiment_stage():
 status("experiment_inventory")
 # Snapshot source without moving shared live code.
 paths=[]
 for n in ["src","experiments","third_party","AGENTS.md"]:
  paths+=files_under(ROOT/n)
 snapshot("source_snapshot",paths,False)
 units=[];deferred=[]
 for d in sorted((ROOT/"outputs").iterdir()):
  if not d.is_dir() or d.is_symlink() or d.name in PROTECTED or d.name.startswith("_"):continue
  candidates=[]
  for p in files_under(d):
   if p.name not in {"summary.json","result.json","training_complete.json","completed.json","complete.json"}:continue
   try:o=read(p)
   except Exception:continue
   if not isinstance(o,dict):continue
   finished=o.get("status") in {"complete","completed","finished","success"}
   if p.name=="result.json":finished=finished or ("test" in o and ("val" in o or "best_3d" in o))
   if finished:candidates.append(p.parent)
  # Highest explicitly completed subtree only; no assumed completion for siblings.
  accepted=[]
  for p in sorted(set(candidates),key=lambda x:len(x.parts)):
   if any(p==x or x in p.parents for x in accepted):continue
   accepted.append(p)
  units+=accepted
  if not accepted:deferred.append(d.name)
 save(AUDIT/"experiment_plan.json",dict(created_utc=now(),units=[str(p) for p in units],protected=sorted(PROTECTED),deferred_no_completion_evidence=deferred,cleanup_extensions=sorted(BIN_EXT),live_source_retained=True))
 total=0
 for i,p in enumerate(units):
  status("archiving_completed_experiments",index=i,total=len(units),unit=str(p))
  s=snapshot(str(p.relative_to(ROOT)),files_under(p),True);total+=s["freed_bytes"]
 save(AUDIT/"experiments_complete.json",dict(units=len(units),freed_bytes=total,deferred=deferred,protected=sorted(PROTECTED),utc=now()))
def zip_stage():
 arch=ROOT/"data/egobody_full/archives";destdir=EOS/"egobody_original_zips";destdir.mkdir(parents=True,exist_ok=True)
 # Biggest first frees working room without local staging.
 known={p.name for p in arch.glob("*.zip")}
 for state in (AUDIT/"raw_zips").glob("*.json") if (AUDIT/"raw_zips").exists() else []:
  known.add(read(state)["source"].rsplit("/",1)[-1])
 names=sorted([arch/n for n in known],key=lambda p:p.stat().st_size if p.exists() else 0,reverse=True)
 states=[]
 for i,src in enumerate(names):
  jobs_guard();rec=AUDIT/"raw_zips"/(src.name+".json")
  if rec.exists() and read(rec).get("status")=="complete":
   s=read(rec);assert Path(s["destination"]).stat().st_size==s["bytes"];states.append(s);continue
  if rec.exists() and read(rec).get("status")=="verified":
   s=read(rec);dest=Path(s["destination"])
   assert dest.stat().st_size==s["bytes"] and sha(dest)==s["sha256"]
   if src.is_symlink():assert src.resolve()==dest.resolve()
   else:
    if src.exists():
     assert unchanged(src,s["source_stat"]) and sha(src)==s["sha256"]
     src.unlink()
    src.symlink_to(dest)
   s.update(status="complete",source_is_cold_archive_symlink=True,completed_utc=now())
   save(rec,s);states.append(s);continue
  assert not src.is_symlink(),"Unrecorded ZIP symlink "+str(src)
  status("archiving_original_zip",index=i,total=len(names),name=src.name)
  orig=stat(src);dest=destdir/(src.stem+"."+uuid.uuid4().hex[:8]+".zip");h=hashlib.sha256()
  with src.open("rb") as f,dest.open("xb") as g:
   for b in iter(lambda:f.read(8*2**20),b""):g.write(b);h.update(b)
  assert unchanged(src,orig)
  assert dest.stat().st_size==orig["bytes"] and sha(dest)==h.hexdigest(),"ZIP copy mismatch"
  s=dict(status="verified",source=str(src),destination=str(dest),bytes=orig["bytes"],sha256=h.hexdigest(),source_stat=orig,verified_utc=now())
  save(rec,s);jobs_guard()
  assert unchanged(src,orig),"source changed before unlink"
  src.unlink()
  # Compatibility link only for historical readers; the new dataset uses extracted local members.
  src.symlink_to(dest)
  s.update(status="complete",source_is_cold_archive_symlink=True,completed_utc=now());save(rec,s);states.append(s)
  log("zip_archived",name=src.name,freed_GiB=orig["bytes"]/2**30)
 save(AUDIT/"raw_zips_complete.json",dict(status="complete",files=states,total_bytes=sum(x["bytes"] for x in states),utc=now()))
 idx=destdir/"INDEX.json"
 if not idx.exists():
  b=json.dumps(read(AUDIT/"raw_zips_complete.json"),ensure_ascii=False,indent=2).encode()
  with idx.open("xb") as f:f.write(b)
  assert idx.read_bytes()==b
def prepare_metadata():
 status("preparing_new_dataset_metadata")
 src=ROOT/"outputs/egobody_surface_official_v1"
 labels=DATA/"labels";labels.mkdir(parents=True,exist_ok=True)
 for p in src.iterdir():
  if p.is_file():
   dst=labels/p.name
   if not dst.exists():shutil.copy2(p,dst)
   assert sha(dst)==sha(p)
 rows=[json.loads(l) for l in (labels/"manifest.jsonl").open()]
 recs=sorted({x["recording"] for x in rows})
 old=ROOT/"outputs/egobody_full_gt_20261021";params=read(old/"camera_parameters.json")
 calib=DATA/"calibration";calib.mkdir(parents=True,exist_ok=True)
 extr={"sub_1":"kinect_11to12_color.json","sub_2":"kinect_13to12_color.json","sub_3":"kinect_14to12_color.json","sub_4":"kinect_15to12_color.json"}
 for rec in recs:
  with gzip.open(old/"index"/(rec+".json.gz"),"rt") as f:idx=json.load(f)
  c=idx["calibration"];cams={}
  for cam in CAMERAS:
   if cam!="master" and "cal_trans/"+extr[cam] not in c:continue
   ir=params[f"kinect_cam_params/kinect_{cam}/IR.json"];rgb=params[f"kinect_cam_params/kinect_{cam}/Color.json"]
   T=np.eye(4) if cam=="master" else np.asarray(c["cal_trans/"+extr[cam]]["trans"],float)
   cams[cam]=dict(depth_K=ir["camera_mtx"],depth_distortion=ir["k"],rgb_K=rgb["camera_mtx"],rgb_distortion=rgb["k"],rgb_to_master=T.tolist(),depth_to_master=(T@np.asarray(ir["ext_depth2color"])).tolist())
  save(calib/(rec+".json"),dict(recording=rec,cameras=cams,official_calibration=c,coordinate_frame="master_Kinect_RGB",unit="m",depth_scale_m=.000125))
 # Preserve all device poses and PV transforms as local files, no old gaze-origin cache as input.
 arch=ROOT/"data/egobody_full/archives"
 for zn,pred in [("egocentric_gaze.zip",lambda n:n.endswith("_head_hand_eye.csv")),("egocentric_color.zip",lambda n:n.endswith("_pv.txt")),("calibrations.zip",lambda n:n.endswith(".json")),("kinect_cam_params.zip",lambda n:n.endswith(".json"))]:
  extract_zip(zn,None,pred,DATA/"metadata")
 for n in ["data_splits.csv","data_info_release.csv","transf_matrices_all_seqs.pkl"]:
  p=arch/n
  if p.exists():
   dest=DATA/"metadata"/n;dest.parent.mkdir(parents=True,exist_ok=True)
   if not dest.exists():shutil.copy2(p,dest)
   assert sha(dest)==sha(p)
 save(DATA/"DATASET.json",dict(status="preparing",samples=len(rows),by_split=dict(collections.Counter(x["split"] for x in rows)),geometry="measured Kinect depth only; no Pi3X",point_cloud="lossless implicit representation: original uint16 depth + calibration; dataset.point_cloud reconstructs all valid pixels without downsampling",old_candidates=False,labels=str(labels),semantic="lossless byteshuffle2-zstd float16, missing views recorded explicitly",utc=now()))
 return rows
def extract_zip(name,needed,predicate,outbase):
 record=AUDIT/"extraction"/(name+"."+outbase.name+".json")
 if record.exists() and read(record).get("status")=="complete":return
 src=ROOT/"data/egobody_full/archives"/name
 statepath=record.with_suffix(".files.jsonl");statepath.parent.mkdir(parents=True,exist_ok=True)
 seen=set();total=0
 with zipfile.ZipFile(src) as z,statepath.open("w") as audit:
  items=[i for i in z.infolist() if not i.is_dir() and (i.filename in needed if needed is not None else predicate(i.filename))]
  if needed is not None:assert {i.filename for i in items}==needed,"Missing requested ZIP members"
  estimate=sum(i.file_size for i in items if not (outbase/i.filename).exists());space(estimate+2**30)
  for num,i in enumerate(items):
   rel=Path(i.filename);assert not rel.is_absolute() and ".." not in rel.parts
   dst=outbase/rel;dst.parent.mkdir(parents=True,exist_ok=True)
   if num%1000==0:
    space(2**30);status("extracting_local_members",archive=name,done=num,total=len(items))
   h=hashlib.sha256();crc=0;n=0
   # Existing output is only accepted after its bytes are checked against the ZIP's CRC.
   if dst.exists():
    with dst.open("rb") as f:
     for b in iter(lambda:f.read(4*2**20),b""):h.update(b);crc=zlib.crc32(b,crc);n+=len(b)
    assert n==i.file_size and crc&0xffffffff==i.CRC
   else:
    tmp=dst.with_name(dst.name+".partial")
    with z.open(i) as f,tmp.open("wb") as g:
     for b in iter(lambda:f.read(4*2**20),b""):g.write(b);h.update(b);crc=zlib.crc32(b,crc);n+=len(b)
    assert n==i.file_size and crc&0xffffffff==i.CRC
    assert sha(tmp)==h.hexdigest()
    tmp.replace(dst)
   total+=n;seen.add(i.filename);audit.write(json.dumps(dict(member=i.filename,path=str(dst),bytes=n,sha256=h.hexdigest()))+"\n")
 save(record,dict(status="complete",archive=name,members=len(seen),bytes=total,files_audit=str(statepath),utc=now()))
def local_rgbd(rows):
 for name,key in [("kinect_color.zip","exo_rgb_members"),("kinect_depth.zip","exo_depth_members")]:
  needed={v for row in rows for v in row[key].values()}
  extract_zip(name,needed,None,DATA/"raw")
 from .dataset import point_cloud
 # Exercise both splits and every recording against the preserved labels.
 byrec={}
 for row in rows:byrec.setdefault(row["recording"],row)
 checks=[]
 for row in byrec.values():
  cloud=point_cloud(row);assert len(cloud)>0 and np.isfinite(cloud).all()
  checks.append(dict(recording=row["recording"],sample_id=row["sample_id"],points=len(cloud)))
 save(AUDIT/"depth_cloud_preflight.json",dict(status="passed",recordings=len(checks),checks=checks,all_depth_pixels=True,downsampling=False,utc=now()))
def legacy_stage(rows):
 base=ROOT/"outputs/_storage_audit/nas_to_eos_20261030/full_archive"
 destdir=EOS/"egobody_legacy_without_candidates";destdir.mkdir(parents=True,exist_ok=True)
 wanted={f'EgoBody_{x["recording"]}_{x["frame"]}':x for x in rows}
 states=[];restored=[]
 for n,record in enumerate(sorted((base/"records").glob("*.json"))):
  old=read(record);rec=old["recording"];statepath=AUDIT/"legacy"/(rec+".json")
  if statepath.exists() and read(statepath).get("status")=="complete":
   s=read(statepath);states.append(s);restored+=s["restored"];continue
  status("restore_semantic_prune_candidates",recording=rec,index=n,total=118)
  src=Path(old["destination"]);packed=read(base/"manifests"/(rec+".json"));expected_old=packed["expected_members"]
  assert sha(src)==packed["archive_sha256"],"Legacy archive hash mismatch"
  dest=destdir/(rec+"."+uuid.uuid4().hex[:8]+".tar.zst");expected={};seen=set();dropped=[];features=[]
  inp=subprocess.Popen(["zstd","-q","-d","-c",str(src)],stdout=subprocess.PIPE)
  with dest.open("xb") as output:
   cp=subprocess.Popen(["zstd","-q","-3","-T2","-c"],stdin=subprocess.PIPE,stdout=output)
   try:
    with tarfile.open(fileobj=inp.stdout,mode="r|") as tf,tarfile.open(fileobj=cp.stdin,mode="w|",format=tarfile.PAX_FORMAT) as out:
     for m in tf:
      assert m.isfile() and m.name in expected_old and m.name not in seen
      data=tf.extractfile(m).read();e=expected_old[m.name]
      assert len(data)==e["bytes"] and hashlib.sha256(data).hexdigest()==e["sha256"]
      seen.add(m.name)
      if m.name.startswith("candidates/"):dropped.append(dict(member=m.name,**e));continue
      # Preserve all other historical bytes, including unused Pi3X and original metadata.
      add_bytes(out,m.name,data,expected)
      path=Path(m.name)
      if path.name=="semantic.npy" and path.parent.name in wanted:
       row=wanted[path.parent.name];x=np.load(io.BytesIO(data),allow_pickle=False)
       slots=[CAMERAS.index(c) for c in row["exo_rgb_members"] if np.any(x[CAMERAS.index(c)].view(np.uint8))]
       payload=encode(x,slots);xx,h=decode(payload)
       assert np.array_equal(xx[slots].view(np.uint8),x[slots].view(np.uint8))
       from .dataset import semantic_path
       fp=semantic_path(row);space(len(payload)+2**30);fp.parent.mkdir(parents=True,exist_ok=True)
       if fp.exists():assert fp.read_bytes()==payload
       else:
        tmp=fp.with_name(fp.name+".partial");tmp.write_bytes(payload);assert decode(tmp.read_bytes())[1]==h;tmp.replace(fp)
       features.append(dict(sample_id=row["sample_id"],path=str(fp),slots=slots,bytes=len(payload),source_sha256=e["sha256"],sha256=hashlib.sha256(payload).hexdigest(),complete=set(slots)>={CAMERAS.index(c) for c in row["exo_rgb_members"]}))
     assert seen==set(expected_old)
     while inp.stdout.read(8*2**20):pass
     assert inp.wait()==0
     add_bytes(out,"RETENTION_20261101.json",json.dumps(dict(old_archive=str(src),dropped_candidate_files=dropped,retention="All non-candidate original files retained byte-for-byte. Pi3X archived but not used.",utc=now())).encode(),expected)
    cp.stdin.close();assert cp.wait()==0
   finally:
    if inp.poll() is None:inp.kill();inp.wait()
    if cp.poll() is None:cp.kill();cp.wait()
  v=archive_verify(dest,expected)
  s=dict(status="complete",recording=rec,old_archive=str(src),old_archive_bytes=src.stat().st_size,old_sha256=packed["archive_sha256"],new_archive=str(dest),verification=v,dropped_candidates=dropped,restored=features,completed_utc=now())
  save(statepath,s);states.append(s);restored+=features
 # Only after all replacements and the new authoritative index are durable, remove the 118 obsolete objects.
 index=dict(status="complete",records=states,utc=now(),retention="No legacy candidate file payloads; all other original members retained")
 ip=destdir/"INDEX.json"
 if not ip.exists():
  raw=json.dumps(index,ensure_ascii=False,indent=2).encode()
  with ip.open("xb") as f:f.write(raw)
  assert ip.read_bytes()==raw
 else:assert len(read(ip)["records"])==118
 save(AUDIT/"legacy_replacement_index.json",index)
 for s in states:
  p=Path(s["old_archive"]);jobs_guard()
  if p.exists():
   assert p.stat().st_size==s["old_archive_bytes"]
   assert Path(s["new_archive"]).stat().st_size==s["verification"]["bytes"]
   p.unlink()
 # Do not erase unknown retry objects; list them for explicit inventory.
 olddir=Path(states[0]["old_archive"]).parent
 remaining=[dict(path=str(p),bytes=p.stat().st_size) for p in olddir.glob("*.tar.zst")]
 save(AUDIT/"legacy_complete.json",dict(status="complete",recordings=len(states),restored=len(restored),restored_complete=sum(x["complete"] for x in restored),restored_bytes=sum(x["bytes"] for x in restored),candidate_files_removed=sum(len(x["dropped_candidates"]) for x in states),new_index=str(ip),old_unindexed_retry_objects=remaining,utc=now()))
 pointer=ROOT/"data/egobody_pi3x_siglip2_archive/ARCHIVE_LOCATION.json"
 shutil.copy2(pointer,AUDIT/"ARCHIVE_LOCATION.before.json")
 obj=read(pointer);obj.update(status="archived_without_legacy_candidates",destination=str(destdir),authoritative_archive_index=str(ip),legacy_candidates_removed=True,Pi3X="Retained cold only; new EgoBody uses measured Kinect depth",current_semantic_directory=str(DATA/"siglip2"),previous_index_historical_only=True,updated_utc=now())
 save(pointer,obj)
 available={x["sample_id"]:x for x in restored}
 missing=[dict(sample_id=x["sample_id"],recording=x["recording"],frame=x["frame"],required_cameras=list(x["exo_rgb_members"]),reason="missing_legacy_semantic" if x["sample_id"] not in available else "missing_required_views") for x in rows if x["sample_id"] not in available or not available[x["sample_id"]]["complete"]]
 p=AUDIT/"missing_siglip2.jsonl"
 with p.open("w") as f:
  for x in missing:f.write(json.dumps(x)+"\n")
 view_count=sum(len(x["exo_rgb_members"]) for x in rows)
 expected=view_count*1152*24*32*2*.854
 save(DATA/"READINESS.json",dict(status="base_rgbd_ready_semantic_partial",samples=len(rows),local_rgbd=True,local_calibration=True,local_GT=True,depth_cloud_reader_verified=True,Pi3X=False,legacy_candidates=False,semantic_ready=sum(x["complete"] for x in restored),semantic_missing=len(missing),missing_list=str(p),full_semantic_estimated_bytes=expected,semantic_current_bytes=sum(x["bytes"] for x in restored),free_bytes=shutil.disk_usage(ROOT).free,reserve_bytes=RESERVE,utc=now()))
def main():
 raise RuntimeError("Automatic approval review rejected bulk source cleanup; use copy_only pending fixed-manifest approval.")
 AUDIT.mkdir(parents=True,exist_ok=True);EOS.mkdir(parents=True,exist_ok=True);DATA.mkdir(parents=True,exist_ok=True)
 lock=(AUDIT/"run.lock").open("w");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 save(AUDIT/"allocation.json",dict(job_id=os.environ.get("SLURM_JOB_ID"),node=os.environ.get("SLURMD_NODENAME"),cpus=os.environ.get("SLURM_CPUS_PER_TASK"),gpus=0,started_utc=now()))
 try:
  jobs_guard();space();experiment_stage();zip_stage()
  rows=prepare_metadata();local_rgbd(rows);legacy_stage(rows)
  status("cpu_migration_complete_semantic_generation_pending",readiness=str(DATA/"READINESS.json"))
 except BaseException as e:
  save(AUDIT/"failed.json",dict(error=repr(e),traceback=traceback.format_exc(),utc=now(),note="Only individually verified copies may have had local source removed. Remaining originals and all successful archive records are retained; resume uses records."))
  status("stopped",error=repr(e));raise
if __name__=="__main__":main()
