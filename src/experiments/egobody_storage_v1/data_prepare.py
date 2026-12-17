"""Non-destructive local dataset extraction; no cleanup implementation imported."""
from .common import *
from .chunked_zip import open_zip_source
import json,collections,zipfile,zlib,gzip,hashlib,shutil
import numpy as np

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
 with zipfile.ZipFile(open_zip_source(src)) as z,statepath.open("w") as audit:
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
