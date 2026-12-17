"""Bounded, resumable EgoBody RGB-D pilot download.
Credentials are accepted only through stdin and remain in memory.
No target reconstruction, training or automatic human approval is performed.
"""
from __future__ import annotations
import csv, hashlib, io, json, math, os, re, struct, sys, threading, time, zipfile, zlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
import requests
import numpy as np
from PIL import Image, ImageDraw

PROJECT=Path("/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project")
ROOT=PROJECT/"data/egobody_pilot_20261017"
OUT=PROJECT/"outputs/dataset_readiness_20261017/egobody"
BASE="https://egobody.ethz.ch/data/dataset/"
RECS=["recording_20220312_S28_S29_03","recording_20210907_S02_S01_01","recording_20220315_S21_S30_02"]
AUTH=None
LOCK=threading.Lock()
BYTES=0
START=time.monotonic()
ARCHIVES={}
CAP=2*1024**3
def now(): return datetime.now(timezone.utc).isoformat()
def dump(path,obj):
 path.parent.mkdir(parents=True,exist_ok=True)
 temp=path.with_name(path.name+".tmp")
 temp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False))
 temp.replace(path)
def status(phase,**kw):
 dump(OUT/"download_status.json",{"phase":phase,"updated_utc":now(),"network_bytes_this_run":BYTES,"elapsed_sec":round(time.monotonic()-START,1),**kw})
 print(json.dumps({"phase":phase,**kw},ensure_ascii=False),flush=True)
def official_response(name,start,end):
 for attempt in range(5):
  try:
   r=requests.get(BASE+name,auth=AUTH,headers={"Range":f"bytes={start}-{end}","Accept-Encoding":"identity"},stream=True,timeout=(15,60))
   if r.status_code in (401,403):r.close();raise PermissionError("Official server authentication rejected")
   r.raise_for_status()
   match=re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)",r.headers.get("Content-Range",""))
   if r.status_code!=206 or not match or int(match[1])!=start or int(match[2])!=end:
    r.close();raise ValueError("Server did not honor exact bounded Range request")
   return r
  except (requests.RequestException,ValueError):
   if attempt==4:raise
   time.sleep(attempt+1)
def probe(name):
 r=official_response(name,0,0)
 size=int(r.headers["Content-Range"].split("/")[-1])
 item={"archive":name,"bytes":size,"etag":r.headers.get("ETag"),"last_modified":r.headers.get("Last-Modified")}
 r.close()
 ARCHIVES[name]=item
 dump(ROOT/"audit/archive_sizes.json",ARCHIVES)
 return size
def blob(name,start,end):
 global BYTES
 if end<start:return b""
 if name not in ARCHIVES:probe(name)
 if start<0 or end>=ARCHIVES[name]["bytes"]:raise ValueError("Invalid archive byte range")
 if end-start+1>256*1024**2:raise ValueError("ZIP read over 256 MiB cap")
 cache=ROOT/"downloads/ranges"/name/(str(start)+"-"+str(end)+".bin")
 cache.parent.mkdir(parents=True,exist_ok=True)
 n=end-start+1
 if cache.exists():
  if cache.stat().st_size==n:return cache.read_bytes()
  raise ValueError("Cache size mismatch")
 part=cache.with_suffix(".part")
 offset=part.stat().st_size if part.exists() else 0
 if offset>n:raise ValueError("Partial range cache oversized")
 if n>1024**2:
  prefix=part.read_bytes() if part.exists() else b""
  chunks=[(start+i,min(end,start+i+256*1024-1)) for i in range(len(prefix),n,256*1024)]
  with ThreadPoolExecutor(max_workers=8) as pool:
   pieces=list(pool.map(lambda bounds:blob(name,*bounds),chunks))
  with part.open("wb") as f:
   f.write(prefix)
   for piece in pieces:f.write(piece)
  if part.stat().st_size!=n:raise ValueError("Parallel range concatenation mismatch")
  part.replace(cache)
  return cache.read_bytes()
 tries=0
 while offset<n:
  lo=start+offset;hi=min(end,lo+256*1024-1)
  try:
   r=official_response(name,lo,hi)
   if r.headers.get("ETag")!=ARCHIVES[name]["etag"]:raise ValueError("Archive version changed during download")
   received=0
   with part.open("ab") as f:
    for b in r.iter_content(128*1024):
     if received+len(b)>hi-lo+1:raise ValueError("Range transfer cap exceeded")
     f.write(b);received+=len(b)
     with LOCK:
      BYTES+=len(b)
      if BYTES>CAP:raise ValueError("Pilot transfer cap exceeded")
   r.close()
   offset=part.stat().st_size
   if received!=hi-lo+1:raise requests.ConnectionError("Truncated range transfer")
   tries=0
  except requests.RequestException:
   offset=part.stat().st_size if part.exists() else 0
   tries+=1
   if tries>4:raise
   time.sleep(tries)
 if part.stat().st_size!=n:raise ValueError("Incomplete cache")
 part.replace(cache)
 return cache.read_bytes()
class RemoteZip(io.RawIOBase):
 def __init__(self,name):
  self.name=name
  self.size=probe(name)
  self.pos=0
  self.tail_start=max(0,self.size-65558)
  self.tail=blob(name,self.tail_start,self.size-1)
 def seekable(self):return True
 def tell(self):return self.pos
 def seek(self,offset,whence=0):
  self.pos=offset+(0 if whence==0 else self.pos if whence==1 else self.size)
  return self.pos
 def read(self,n=-1):
  n=min(n if n>=0 else self.size-self.pos,self.size-self.pos)
  if n<=0:return b""
  if self.pos>=self.tail_start:
   value=self.tail[self.pos-self.tail_start:self.pos-self.tail_start+n]
  else:value=blob(self.name,self.pos,self.pos+n-1)
  self.pos+=len(value);return value
def index(name,recordings=RECS,selector=None):
 cache=ROOT/"audit"/(name+".selected_index.json")
 if cache.exists() and selector is None:
  return json.loads(cache.read_text())
 if selector is None and name in ["kinect_color.zip","kinect_depth.zip"]:
  try:
   rows=targeted_index(name)
   dump(cache,rows)
   return rows
  except Exception as exc:
   if isinstance(exc,PermissionError):raise
   print("SELECTED_CATALOG_FALLBACK",name,type(exc).__name__,flush=True)
 status("indexing",archive=name)
 with zipfile.ZipFile(RemoteZip(name)) as archive:
  rows=[{"name":i.filename,"offset":i.header_offset,"compressed":i.compress_size,"size":i.file_size,"method":i.compress_type,"crc":i.CRC} for i in archive.infolist() if not i.is_dir() and (selector(i.filename) if selector is not None else any(rec in i.filename for rec in recordings))]
 if selector is None:dump(cache,rows)
 print("INDEXED",name,len(rows),flush=True)
 return rows
def extract(name,row):
 path=(ROOT/row["name"]).resolve()
 if not path.is_relative_to(ROOT.resolve()):raise ValueError("Unsafe ZIP path")
 if path.exists() and path.stat().st_size==row["size"] and zlib.crc32(path.read_bytes())==row["crc"]:
  return path
 header=blob(name,row["offset"],row["offset"]+29)
 if header[:4]!=b"PK\x03\x04":raise ValueError("Invalid local ZIP header")
 n,e=struct.unpack_from("<HH",header,26)
 begin=row["offset"]+30+n+e
 packed=blob(name,begin,begin+row["compressed"]-1)
 raw=zlib.decompress(packed,-15) if row["method"]==8 else packed if row["method"]==0 else None
 if raw is None or len(raw)!=row["size"] or zlib.crc32(raw)!=row["crc"]:raise ValueError("ZIP size/CRC mismatch")
 path.parent.mkdir(parents=True,exist_ok=True)
 temp=path.with_name(path.name+".part");temp.write_bytes(raw);temp.replace(path)
 return path
def small(name):
 size=probe(name)
 if size>16*1024**2:raise ValueError("Not a small metadata file")
 data=blob(name,0,size-1);path=ROOT/name
 if not path.exists():path.write_bytes(data)
 return path
def public(name,url):
 path=ROOT/"audit/sources"/name
 if path.exists():return path
 r=requests.get(url,timeout=45);r.raise_for_status()
 if len(r.content)>2*1024**2:raise ValueError("Unexpected source size")
 path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(r.content)
 return path
def load_gaze(path):
 times=[];values=[]
 for row in csv.reader(path.open()):
  times.append(int(row[0]));values.append([float(x) for x in row[851:861]])
 times=np.asarray(times,dtype=np.int64);values=np.asarray(values,dtype=float)
 order=np.argsort(times);return times[order],values[order]
def choose(meta,ego,gaze,exo,depth,actions):
 chosen=[];picks=[]
 lookup_exo=defaultdict(list);lookup_depth=defaultdict(list)
 for row in exo:
  p=Path(row["name"]);m=re.search(r"frame_(\d+)\.jpg$",p.name)
  if m:lookup_exo[(p.parts[1],int(m[1]))].append(row)
 for row in depth:
  p=Path(row["name"]);m=re.search(r"frame_(\d+)\.png$",p.name)
  if m:lookup_depth[(p.parts[1],int(m[1]))].append(row)
 for rec in RECS:
  info=meta[rec];a,b=int(info["start_frame"]),int(info["end_frame"])
  candidates=[]
  gaze_path=next((ROOT/"egocentric_gaze"/rec).glob("*/*_head_hand_eye.csv"))
  times,values=load_gaze(gaze_path)
  ray_good=(values[:,0]==1)&np.isfinite(values[:,1:4]).all(1)&np.isfinite(values[:,5:8]).all(1)&(np.linalg.norm(values[:,5:8],axis=1)>1e-8)
  pv=next((ROOT/"egocentric_color"/rec).glob("*/*_pv.txt"))
  with pv.open() as f:
   reader=csv.reader(f);next(reader);pv_times={int(r[0]) for r in reader}
  diagnostics=defaultdict(int)
  for row in ego:
   p=Path(row["name"])
   if rec not in row["name"] or p.suffix!=".jpg":continue
   m=re.search(r"frame_(\d+)\.jpg$",p.name)
   if not m or not a<=int(m[1])<=b:continue
   fid=int(m[1]);timestamp=int(p.name.split("_")[0])
   diagnostics["rgb_frames_in_official_span"]+=1
   k=int(np.searchsorted(times,timestamp))
   choices=[i for i in [k-1,k] if 0<=i<len(times)]
   k=min(choices,key=lambda i:abs(int(times[i])-timestamp))
   dt=abs(int(times[k])-timestamp)/10000
   if timestamp<int(times[0]) or timestamp>int(times[-1]) or dt>20:
    diagnostics["gaze_time_mismatch"]+=1;continue
   if not ray_good[k]:diagnostics["invalid_ray"]+=1;continue
   if timestamp not in pv_times:diagnostics["missing_pv_pose"]+=1;continue
   rgbrows=lookup_exo[(rec,fid)];drows=lookup_depth[(rec,fid)]
   common={Path(r["name"]).parent.name for r in rgbrows}&{Path(r["name"]).parent.name for r in drows}
   if not common:diagnostics["no_synchronized_RGBD"]+=1;continue
   distance=float(values[k,9])
   candidates.append({"frame":fid,"ego":row["name"],"exo":[r["name"] for r in rgbrows if Path(r["name"]).parent.name in common],"exo_depth":[r["name"] for r in drows if Path(r["name"]).parent.name in common],"ego_timestamp_100ns":str(timestamp),"gaze_timestamp_100ns":str(int(times[k])),"gaze_rgb_dt_ms":dt,"ray_valid":True,"raw_recorded_distance_m":distance if math.isfinite(distance) else None,"has_positive_recorded_distance":bool(math.isfinite(distance) and distance>0),"gaze_source":str(gaze_path.relative_to(ROOT)),"pv_source":str(pv.relative_to(ROOT)),"_row":row,"_exo_rows":[r for r in rgbrows if Path(r["name"]).parent.name in common],"_depth_rows":[r for r in drows if Path(r["name"]).parent.name in common]})
  candidates.sort(key=lambda r:r["frame"])
  if not candidates:raise ValueError("No valid synchronized RGB-D candidates: "+rec)
  diagnostics["paired_valid_ray_RGBD_candidates"]=len(candidates)
  # Label availability and time are selection criteria, never model error.
  selected={}
  for has_distance in [False,True]:
   subgroup=[r for r in candidates if r["has_positive_recorded_distance"]==has_distance]
   for i in np.linspace(0,len(subgroup)-1,min(3,len(subgroup))).round().astype(int) if subgroup else []:
    selected[subgroup[i]["frame"]]=subgroup[i]
  for fid in {"recording_20220312_S28_S29_03":1605,"recording_20220315_S21_S30_02":1570}.get(rec,[]),:
   if not isinstance(fid,int):continue
   exact=next((r for r in candidates if r["frame"]==fid),None)
   if exact:selected[fid]=exact
  for i in np.linspace(0,len(candidates)-1,min(10,len(candidates))).round().astype(int):
   if len(selected)>=10:break
   selected[candidates[i]["frame"]]=candidates[i]
  selected=sorted(selected.values(),key=lambda r:r["frame"])
  for sample in selected:
   picks.append(("egocentric_color.zip",sample.pop("_row")))
   picks.extend(("kinect_color.zip",r) for r in sample.pop("_exo_rows"))
   picks.extend(("kinect_depth.zip",r) for r in sample.pop("_depth_rows"))
  chosen.append({**info,"action":actions[rec],"samples":selected,"candidate_screening":dict(diagnostics),"selection":"up to 10 times; positive/missing recorded distance strata plus temporal coverage; not representative GT acceptance","reliable_gt_verified":False})
 return chosen,picks
def review(plan):
 import cv2
 results=[];html=['<meta charset="utf-8"><title>EgoBody RGB-D 下载审查</title><style>body{background:#132035;color:#eee;font:17px sans-serif;margin:30px}img{max-width:100%}a{color:#8fc6ff}section{margin:28px 0}</style><h1>EgoBody 小样本 RGB-D</h1><p>本页仅检查下载、同步及格式；未恢复 3D 落点，未确认可靠 GT。深度按官方 /8 × 0.001 转为米，彩色和 IR 使用不同标定。正距离只表示记录字段，不代表已验证目标。</p>']
 for rec in plan:
  html.append("<h2>"+rec["recording_name"]+" · "+rec["action"]+"</h2>")
  for s in rec["samples"]:
   folder=OUT/"cases"/rec["recording_name"]/str(s["frame"]);folder.mkdir(parents=True,exist_ok=True)
   rgb=[("ego",s["ego"])]+[(Path(p).parent.name,p) for p in s["exo"]]
   tiles=[]
   for cam,rel in rgb:
    image=Image.open(ROOT/rel).convert("RGB");image.thumbnail((640,360))
    tile=Image.new("RGB",(640,400),"#1e304b");tile.paste(image,(0,40))
    ImageDraw.Draw(tile).text((12,12),cam+" RGB",fill="white")
    tiles.append(tile)
   for rel in s["exo_depth"]:
    raw=cv2.imread(str(ROOT/rel),cv2.IMREAD_UNCHANGED)
    if raw is None or raw.ndim!=2:raise ValueError("Bad depth image")
    d=raw.astype(float)/8*0.001;valid=d[np.isfinite(d)&(d>0)]
    low,high=np.percentile(valid,[5,95]) if valid.size else (0,1)
    gray=np.clip((d-low)/max(high-low,1e-8),0,1)
    colored=cv2.applyColorMap((gray*255).astype(np.uint8),cv2.COLORMAP_TURBO)
    colored[d<=0]=0
    image=Image.fromarray(colored[:,:,::-1]);image.thumbnail((640,360))
    tile=Image.new("RGB",(640,400),"#1e304b");tile.paste(image,(0,40))
    ImageDraw.Draw(tile).text((12,12),Path(rel).parent.name+f" depth | valid {valid.size/d.size:.1%}",fill="white")
    tiles.append(tile)
   ncols=3;sheet=Image.new("RGB",(640*ncols,400*math.ceil(len(tiles)/ncols)),"#132035")
   for i,tile in enumerate(tiles):sheet.paste(tile,((i%ncols)*640,(i//ncols)*400))
   sheet.save(folder/"rgbd_contact_sheet.jpg",quality=90)
   sample={**s,"case_id":"EgoBody:"+rec["recording_name"]+":"+str(s["frame"]),"human_review":"pending","geometry_checks":"pending","verified_target_gt":False,"contact_sheet":str((folder/"rgbd_contact_sheet.jpg").relative_to(OUT))}
   dump(folder/"sample.json",sample);results.append(sample)
   html.append(f'<section><h3>frame {s["frame"]} · {len(s["exo"])} 个 Exo RGB-D</h3><p>gaze/RGB 时间差 {s["gaze_rgb_dt_ms"]:.3f} ms；记录距离 {s["raw_recorded_distance_m"]} m（未验证）</p><a href="{sample["contact_sheet"]}"><img src="{sample["contact_sheet"]}"></a></section>')
 (OUT/"index.html").write_text("\n".join(html))
 dump(OUT/"cases.json",results)
 return results
def main():
 global AUTH
 os.umask(0o077)
 cred=json.loads(sys.stdin.readline())
 AUTH=(cred["username"],cred["password"]);del cred
 ROOT.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
 status("metadata")
 for name in ["data_info_release.csv","data_splits.csv"]:small(name)
 meta={r["recording_name"]:r for r in csv.DictReader((ROOT/"data_info_release.csv").open())}
 ap=public("pose2gaze_actions.csv","https://raw.githubusercontent.com/CraneHzm/Pose2Gaze/main/egobody_processing/data_info_actions.csv")
 actions={r["recording_name"]:r["action"] for r in csv.DictReader(ap.open())}
 assert all(actions[r] in ["teach","learn","chat"] for r in RECS),"Excluded catch activities"
 for name in ["calibrations.zip","kinect_cam_params.zip"]:
  path=small(name)
  with zipfile.ZipFile(path) as z:
   for i in z.infolist():
    if i.is_dir():continue
    if name=="calibrations.zip" and not any(r in i.filename for r in RECS):continue
    p=(ROOT/i.filename).resolve()
    if not p.is_relative_to(ROOT.resolve()):raise ValueError("Unsafe small ZIP path")
    p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(z.read(i))
 for name in ["utils.py","release_vis_kinect_pcd.py","release_renderer_fpv_gaze.py"]:
  public("official_"+name,"https://raw.githubusercontent.com/sanweiliti/EgoBody/main/"+name)
 ego=index("egocentric_color.zip");gaze=index("egocentric_gaze.zip")
 metadata=[("egocentric_color.zip",r) for r in ego if r["name"].endswith("_pv.txt")]+[("egocentric_gaze.zip",r) for r in gaze if r["name"].endswith("_head_hand_eye.csv")]
 status("gaze_and_pose",files=len(metadata))
 for archive,row in metadata:extract(archive,row)
 exo=index("kinect_color.zip");depth=index("kinect_depth.zip")
 plan,picks=choose(meta,ego,gaze,exo,depth,actions)
 dump(ROOT/"audit/pilot_selection.json",plan)
 planned=sum(row["compressed"] for _,row in picks)
 if planned>512*1024**2:raise ValueError("Pilot RGBD selected payload over 512 MiB")
 status("downloading_rgbd",cases=sum(len(r["samples"]) for r in plan),selected_files=len(picks),selected_compressed_bytes=planned)
 completed=0
 with ThreadPoolExecutor(max_workers=4) as ex:
  fs=[ex.submit(extract,archive,row) for archive,row in picks]
  for f in as_completed(fs):
   f.result();completed+=1
   if completed%20==0 or completed==len(picks):status("downloading_rgbd",completed=completed,total=len(picks))
 # Grab only OBJ surfaces of the selected scenes, not the full scene archive.
 scenes={r["scene_name"] for r in plan}
 mesh=index("scene_mesh.zip",selector=lambda name:Path(name).suffix==".obj" and any(scene in Path(name).parts for scene in scenes))
 if sum(r["compressed"] for r in mesh)<=128*1024**2:
  status("static_scene_meshes",selected_files=len(mesh),scenes=sorted(scenes))
  for row in mesh:extract("scene_mesh.zip",row)
 cases=review(plan)
 manifest=[]
 for archive,row in metadata+picks+[("scene_mesh.zip",r) for r in mesh]:
  p=ROOT/row["name"]
  if p.exists():
   manifest.append({"archive":archive,"path":row["name"],"bytes":p.stat().st_size,"sha256":hashlib.sha256(p.read_bytes()).hexdigest(),"zip_crc32":row["crc"]})
 dump(ROOT/"audit/downloaded_manifest.json",manifest)
 completion={"completed_utc":now(),"root":str(ROOT),"review":str(OUT/"index.html"),"recordings":len(plan),"cases":len(cases),"ego_rgb":len(cases),"exo_rgb":sum(len(c["exo"]) for c in cases),"exo_depth":sum(len(c["exo_depth"]) for c in cases),"positive_recorded_distance_cases":sum(c["has_positive_recorded_distance"] for c in cases),"missing_recorded_distance_cases":sum(not c["has_positive_recorded_distance"] for c in cases),"max_gaze_rgb_dt_ms":max(c["gaze_rgb_dt_ms"] for c in cases),"network_bytes_this_run":BYTES,"data_bytes":sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file()),"geometry_recovery_run":False,"reliable_gt_count":None,"training_started":False,"human_review":"pending"}
 dump(ROOT/"audit/download_complete.json",completion)
 dump(OUT/"download_complete.json",completion)
 status("complete",**completion)

def central_entries(data,base,prefix):
 """Parse complete central-directory entries in a bounded block."""
 pos=data.find(b"PK\x01\x02");rows=[]
 while pos>=0 and pos+46<=len(data):
  f=struct.unpack_from("<4s6H3I5H2I",data,pos)
  n,e,c=f[10:13];finish=pos+46+n+e+c
  if finish>len(data):break
  if f[0]!=b"PK\x01\x02" or n>4096:break
  name=data[pos+46:pos+46+n].decode("utf-8" if f[3]&0x800 else "cp437")
  extra=data[pos+46+n:pos+46+n+e]
  raw_size,packed_size,offset=f[9],f[8],f[16]
  cursor=0
  while cursor+4<=len(extra):
   tag,length=struct.unpack_from("<HH",extra,cursor);body=extra[cursor+4:cursor+4+length];cursor+=4+length
   if tag==1:
    q=0
    if raw_size==0xffffffff:raw_size=struct.unpack_from("<Q",body,q)[0];q+=8
    if packed_size==0xffffffff:packed_size=struct.unpack_from("<Q",body,q)[0];q+=8
    if offset==0xffffffff:offset=struct.unpack_from("<Q",body,q)[0]
  if name.startswith(prefix):
   rows.append({"name":name,"offset":offset,"compressed":packed_size,"size":raw_size,"method":f[4],"crc":f[7],"_central":base+pos,"_end":base+finish})
  pos=finish
  if data[pos:pos+4]!=b"PK\x01\x02":break
 return rows

def targeted_index(name):
 """Locate the three recording folders without fetching unrelated catalogs.
 This produces a selected-recording catalog, not global dataset statistics.
 All payloads still require local-header, size, and CRC verification.
 """
 remote=RemoteZip(name)
 endrec=zipfile._EndRecData(remote)
 start,size=endrec[zipfile._ECD_OFFSET],endrec[zipfile._ECD_SIZE]
 end=start+size-1;prefix=name.removesuffix(".zip")+"/"
 step=128*1024
 positions=list(range(start,end+1,step))
 # Distributed probing avoids waiting for unrelated recording folders in order.
 import random
 random.Random(42).shuffle(positions)
 seeds={};finished=0
 status("indexing_selected_recordings",archive=name,probe_blocks=len(positions))
 def sample(pos):
  return central_entries(blob(name,pos,min(end,pos+2047)),pos,prefix)
 with ThreadPoolExecutor(max_workers=8) as pool:
  futures={pool.submit(sample,pos):pos for pos in positions}
  for task in as_completed(futures):
   for row in task.result():
    for rec in RECS:
     if rec in Path(row["name"]).parts:seeds.setdefault(rec,row["_central"])
   finished+=1
   if finished%100==0:print("CATALOG_PROBES",name,finished,"found",len(seeds),flush=True)
   if len(seeds)==len(RECS):
    for future in futures:future.cancel()
    break
 if len(seeds)!=len(RECS):raise ValueError("Selected recording was not located by bounded probes")
 selected=[]
 for rec,seed in seeds.items():
  left=max(start,seed-256*1024);right=min(end,seed+256*1024)
  for attempt in range(16):
   rows=central_entries(blob(name,left,right),left,prefix)
   belongs=lambda r:rec in Path(r["name"]).parts
   target=[r for r in rows if belongs(r)]
   if not target:raise ValueError("Selected central-directory block missing recording")
   a=next(i for i,r in enumerate(rows) if belongs(r))
   b=len(rows)-1-next(i for i,r in enumerate(reversed(rows)) if belongs(r))
   left_closed=left==start or a>0
   right_closed=right==end or b<len(rows)-1
   if left_closed and right_closed:
    selected.extend({k:v for k,v in r.items() if not k.startswith("_")} for r in target if not r["name"].endswith("/"))
    break
   if not left_closed:left=max(start,left-256*1024)
   if not right_closed:right=min(end,right+256*1024)
  else:raise ValueError("Recording folder boundaries could not be verified")
  print("CATALOG_RECORDING",rec,"files",len(target),flush=True)
 if len({r["name"] for r in selected})!=len(selected):raise ValueError("Duplicate selected ZIP entries")
 dump(ROOT/"audit"/(name+".catalog_method.json"),{"method":"selected_recording_central_directory_blocks","central_directory_bytes":size,"probe_blocks_read":finished,"recordings":RECS,"selected_files":len(selected),"folder_boundaries_checked":True,"global_case_counts_claimed":False})
 return selected

if __name__=="__main__":
 try:main()
 except Exception as error:
  status("failed",error_type=type(error).__name__,error=str(error))
  raise
