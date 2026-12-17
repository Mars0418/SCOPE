"""Bounded official GFIE RGB-D pilot. No model training or target-GT construction."""
import argparse, csv, hashlib, io, json, math, struct, zipfile, zlib
from pathlib import Path
from datetime import datetime, timezone
import requests
import numpy as np
from PIL import Image, ImageDraw

BASE = "https://airobot.nankai.edu.cn/"
ROOT = Path("/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project")
DATA = ROOT / "data/gfie_pilot_v1"
OUT = ROOT / "outputs/dataset_readiness_20261015/gfie"
SOURCES = {
 "download_gfie.sh":"https://raw.githubusercontent.com/nkuhzx/GFIE/main/download_gfie.sh",
 "official_gfie_loader.py":"https://raw.githubusercontent.com/nkuhzx/GFIE/main/dataset/gfie.py",
 "official_infer_engine.py":"https://raw.githubusercontent.com/nkuhzx/GFIE/main/utils/infer_engine.py",
 "official_inference.py":"https://raw.githubusercontent.com/nkuhzx/GFIE/main/inference.py",
 "gazed_egoexo_loader.py":"https://raw.githubusercontent.com/iot-unimore/GazeD/main/mvn/datasets/egoexo.py",
}
def save(path,obj):
 path.parent.mkdir(parents=True,exist_ok=True)
 path.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False))
def prefix(name,n):
 path=DATA/"downloads"/(name+".prefix.part")
 path.parent.mkdir(parents=True,exist_ok=True)
 start=path.stat().st_size if path.exists() else 0
 if start>=n:return path.read_bytes()[:n]
 r=requests.get(BASE+name,headers={"Range":f"bytes={start}-{n-1}","Accept-Encoding":"identity"},stream=True,timeout=(15,60))
 r.raise_for_status()
 if r.status_code!=206 or not r.headers.get("Content-Range","").startswith(f"bytes {start}-"):
  raise RuntimeError("Server did not honor bounded range")
 with path.open("ab") as f:
  received=0
  for b in r.iter_content(65536):
   if received+len(b)>n-start: raise RuntimeError("range budget exceeded")
   f.write(b);received+=len(b)
 r.close()
 if path.stat().st_size!=n:raise RuntimeError("Incomplete range; rerun resumes safely")
 return path.read_bytes()
def entries(data,limit=8):
 result={};pos=0
 while pos+30<=len(data):
  if data[pos:pos+4]!=b"PK\x03\x04":break
  h=struct.unpack_from("<IHHHHHIIIHH",data,pos)
  _,ver,flags,method,tm,dt,crc,packed_size,raw_size,n,e=h
  name=data[pos+30:pos+30+n].decode("utf-8")
  begin=pos+30+n+e
  if flags&8 or packed_size==0xffffffff:raise RuntimeError("Unsupported streamed ZIP entry")
  if begin+packed_size>len(data):break
  packed=data[begin:begin+packed_size]
  pos=begin+packed_size
  if name.endswith("/"):continue
  if raw_size>32*1024**2:raise RuntimeError("Unexpectedly large entry")
  raw=zlib.decompress(packed,-15) if method==8 else packed if method==0 else None
  if raw is None or len(raw)!=raw_size or zlib.crc32(raw)!=crc:raise RuntimeError("ZIP entry integrity failed")
  result[name]=(raw,crc)
  if len(result)>=limit:break
 return result
def main():
 DATA.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
 for name,url in SOURCES.items():
  r=requests.get(url,timeout=30);r.raise_for_status()
  p=OUT/"sources"/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(r.content)
 meta=DATA/"annotation_CameraKinect.zip"
 if not meta.exists():
  r=requests.get(BASE+meta.name,timeout=60);r.raise_for_status()
  tmp=meta.with_suffix(".zip.part");tmp.write_bytes(r.content)
  with zipfile.ZipFile(tmp) as z:
   if z.testzip():raise RuntimeError("Metadata CRC failure")
  tmp.replace(meta)
 with zipfile.ZipFile(meta) as z:
  for item in z.infolist():
   if item.is_dir():continue
   name=Path(item.filename).name
   if name in ["CameraKinect.npy","train_annotation.txt","valid_annotation.txt","test_annotation.txt"]:
    (DATA/name).write_bytes(z.read(item))
 K=np.load(DATA/"CameraKinect.npy",allow_pickle=False).reshape(-1)
 assert len(K)==4 and np.isfinite(K).all()
 counts={};rows_by_key={}
 for split in ["train","valid","test"]:
  rows=list(csv.DictReader((DATA/(split+"_annotation.txt")).open()))
  counts[split]=len(rows)
  for r in rows:rows_by_key[(split,int(r["scene_id"]),int(r["frame_id"]))]=r
 rgb=entries(prefix("rgb001.zip",4*1024**2),8)
 outer=prefix("depth001.zip",4*1024**2)
 h=struct.unpack_from("<IHHHHHIIIHH",outer)
 start=30+h[-2]+h[-1]
 if outer[30:30+h[-2]]!=b"depth.zip" or h[3]!=8:raise RuntimeError("Unexpected official nested depth archive")
 decoder=zlib.decompressobj(-15)
 inner=decoder.decompress(outer[start:],96*1024**2)
 if decoder.unconsumed_tail:raise RuntimeError("Decompression budget exhausted")
 depth=entries(inner,8)
 records=[]
 for name,(raw,crc) in rgb.items():
  p=Path(name)
  if len(p.parts)!=4 or p.suffix!=".jpg":continue
  _,split,scene,frame=p.parts
  mate="depth/"+split+"/"+scene+"/"+p.stem+".npy"
  if mate not in depth:continue
  key=(split,int(scene.removeprefix("scene")),int(p.stem))
  if key not in rows_by_key:continue
  for rel,payload in [(name,raw),(mate,depth[mate][0])]:
   target=(DATA/rel).resolve()
   if not target.is_relative_to(DATA.resolve()):raise RuntimeError("Unsafe archive path")
   target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(payload)
  r=rows_by_key[key]
  im=Image.open(io.BytesIO(raw)).convert("RGB");d=np.load(io.BytesIO(depth[mate][0]),allow_pickle=False)
  assert d.shape[:2]==(im.height,im.width)
  eye=np.array([float(r["eye_"+x]) for x in "XYZ"])
  gaze=np.array([float(r["gaze_"+x]) for x in "XYZ"])
  uv=np.array([float(r["gaze_"+x]) for x in "uv"])
  fx,fy,cx,cy=K
  proj=np.array([fx*gaze[0]/gaze[2]+cx,fy*gaze[1]/gaze[2]+cy])
  u,v=np.rint(uv).astype(int);inside=0<=u<im.width and 0<=v<im.height
  z=float(d[v,u]) if inside else None
  surf=np.array([(u-cx)*z/fx,(v-cy)*z/fy,z]) if z is not None and np.isfinite(z) and z>0 else None
  valid=d[np.isfinite(d)&(d>0)]
  entry={"case_id":f"GFIE:{split}:{scene}:{p.stem}","split":split,
   "rgb":str(DATA/name),"depth":str(DATA/mate),"image_size":[im.width,im.height],
   "eye_3d_official":eye.tolist(),"gaze_3d_official":gaze.tolist(),"gaze_2d_official":uv.tolist(),
   "depth_shape":list(d.shape),"depth_valid_fraction":float(valid.size/d.size),
   "depth_p05_p50_p95_native":np.percentile(valid,[5,50,95]).tolist() if valid.size else None,
   "target_reprojection_error_px":float(np.linalg.norm(proj-uv)),
   "target_pixel_depth_native":z if z is not None and math.isfinite(z) else None,
   "surface_at_target_pixel_native":surf.tolist() if surf is not None else None,
   "surface_to_official_target_distance_native":float(np.linalg.norm(surf-gaze)) if surf is not None else None,
   "status":"real_RGBD_interface_check_only","model_inference_run":False,"human_review":"pending",
   "note":"GT used only for diagnostic overlay; this is not a model result. Native metric unit not relabeled until verified."}
  marked=im.copy();draw=ImageDraw.Draw(marked)
  draw.rectangle([float(r[k]) for k in ["h_x_min","h_y_min","h_x_max","h_y_max"]],outline="#ff9f43",width=5)
  for label,xy,color in [("official eye",[float(r["eye_u"]),float(r["eye_v"])],"#3fe5ff"),("official target",uv,"#ffdf43")]:
   x,y=xy;draw.ellipse((x-13,y-13,x+13,y+13),outline=color,width=5);draw.text((x+18,y-18),label,fill=color,stroke_width=1,stroke_fill="black")
  marked.thumbnail((960,600))
  lo,hi=np.percentile(valid,[5,95]) if valid.size else (0,1)
  gray=np.clip((d-lo)/max(hi-lo,1e-9)*255,0,255);gray[~np.isfinite(d)|(d<=0)]=0
  dm=Image.fromarray(gray.astype(np.uint8)).convert("RGB");dm.thumbnail((960,600))
  sheet=Image.new("RGB",(1920,650),"#112135");sheet.paste(marked,(0,50));sheet.paste(dm,(960,50))
  label=ImageDraw.Draw(sheet);label.text((15,12),entry["case_id"]+" | Official labels, no model prediction; RGB (left), depth (right)",fill="white")
  imgpath=OUT/(scene+"_"+p.stem+".jpg");sheet.save(imgpath,quality=90);entry["review_image"]=imgpath.name
  records.append(entry)
 save(OUT/"pilot.json",{"time_utc":datetime.now(timezone.utc).isoformat(),"official_split_counts":counts,"intrinsics_fx_fy_cx_cy":K.tolist(),"download_cap_prefix_bytes":8*1024**2,"metadata_bytes":meta.stat().st_size,"paired_real_samples":len(records),"cases":records})
 html="<meta charset='utf-8'><title>GFIE 真实 RGB-D 小样本</title><style>body{font:18px sans-serif;background:#112135;color:#eee;margin:30px}img{max-width:100%}section{margin:30px 0}</style><h1>GFIE 真实 RGB-D 接口检查</h1><p>仅验证数据和坐标接口；未训练、未推理。青色为官方眼点，黄色为官方目标，右侧为真实深度。标注单位暂保留 native，待进一步核对。</p>"
 for r in records:html+=f"<section><h2>{r['case_id']}</h2><p>深度有效比例 {r['depth_valid_fraction']:.2%}；目标重投影差 {r['target_reprojection_error_px']:.3f}px；人工审核待定。</p><img src='{r['review_image']}'></section>"
 (OUT/"index.html").write_text(html)
 print(json.dumps({"paired_real_samples":len(records),"split_counts":counts,"output":str(OUT),"cases":records},ensure_ascii=False),flush=True)
if __name__=="__main__":main()
