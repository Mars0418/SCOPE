"""Official GFIE full download, resumable extraction, and file-level audit.
No model training, no inferred GT creation. Data stay on the 5090 server.
"""
from __future__ import annotations
import bisect, concurrent.futures, csv, hashlib, io, json, math, os
import shutil, stat, subprocess, sys, time, traceback, zipfile, zlib
from datetime import datetime, timezone
from pathlib import Path
import requests
import numpy as np
from PIL import Image, ImageDraw

PROJECT = Path("/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project")
ROOT = PROJECT / "data/gfie_v1"
OUT = PROJECT / "outputs/dataset_readiness_20261017/gfie"
DOWNLOADS = ROOT / "downloads"
BASE = "https://airobot.nankai.edu.cn/"
NAMES = [f"rgb{i:03d}.zip" for i in range(1,33)] + [f"depth{i:03d}.zip" for i in range(1,36)] + ["annotation_CameraKinect.zip"]
MANIFEST = DOWNLOADS / "remote_manifest.json"
START = time.monotonic()
CHUNK = 1024**2

def now():
    return datetime.now(timezone.utc).isoformat()

def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False))
    tmp.replace(path)

def status(phase, **kw):
    data = {"phase":phase, "updated_utc":now(), "elapsed_sec":round(time.monotonic()-START,1), **kw}
    save(OUT/"download_status.json", data)
    print(json.dumps(data, ensure_ascii=False), flush=True)

def probe(name):
    for attempt in range(5):
        try:
            with requests.Session() as session:
                session.trust_env = False
                with session.get(BASE+name, headers={"Range":"bytes=0-0","Accept-Encoding":"identity"}, stream=True, timeout=(15,60)) as response:
                    response.raise_for_status()
                    content_range = response.headers.get("Content-Range","")
                    if response.status_code != 206 or not content_range.startswith("bytes 0-0/"):
                        raise ValueError("Official host must support bounded byte ranges")
                    if response.raw.read(1) == b"":
                        raise ValueError("Empty official part")
                    return {"name":name, "url":BASE+name, "bytes":int(content_range.split("/")[-1]),
                            "etag":response.headers.get("ETag"), "last_modified":response.headers.get("Last-Modified")}
        except (requests.RequestException, ValueError):
            if attempt == 4:
                raise
            time.sleep(min(2**attempt,15))

def make_manifest():
    status("probing_official_parts", parts=len(NAMES))
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        items = list(pool.map(probe,NAMES))
    prior = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else None
    if prior:
        old = {x["name"]:x for x in prior["parts"]}
        for row in items:
            was = old.get(row["name"])
            if was and (was["bytes"] != row["bytes"] or was["etag"] != row["etag"]):
                raise ValueError("Official archive changed; refusing to mix versions: "+row["name"])
    total = sum(x["bytes"] for x in items)
    if total > 100*1024**3:
        raise ValueError("Unexpected GFIE transfer size over 100 GiB")
    save(MANIFEST, {"checked_utc":now(),"official_script":"https://github.com/nkuhzx/GFIE/blob/main/download_gfie.sh",
                    "parts":items,"archive_bytes":total,"direct_https":True,"max_parallel_connections":4})
    return items

def download(items):
    if shutil.disk_usage(ROOT).free < 500*1024**3:
        raise OSError("Need at least 500 GiB free for archives, nested ZIP and extracted depth")
    pending = []
    for row in items:
        target = DOWNLOADS/row["name"]
        if target.exists():
            if target.stat().st_size != row["bytes"]:
                raise ValueError("Existing final part has wrong size: "+row["name"])
            continue
        part = target.with_name(target.name+".part")
        if part.exists() and part.stat().st_size > row["bytes"]:
            raise ValueError("Partial file exceeds remote part size")
        pending.append(row)
    if not pending:
        status("archives_downloaded",parts=len(items),archive_bytes=sum(x["bytes"] for x in items))
        return
    # One connection per part keeps progress accounting sequential and limits load.
    lines = []
    for row in pending:
        lines.extend([row["url"],"  out="+row["name"]+".part"])
    input_path = DOWNLOADS/"official_urls.txt"
    input_path.write_text("\n".join(lines)+"\n")
    cmd = ["aria2c","--continue=true","--file-allocation=none","--auto-file-renaming=false",
           "--allow-overwrite=false","--max-concurrent-downloads=4","--max-connection-per-server=1",
           "--split=1","--retry-wait=5","--max-tries=10","--connect-timeout=15","--timeout=60",
           "--lowest-speed-limit=1K","--summary-interval=60","--console-log-level=warn",
           "--download-result=full","--enable-color=false","--check-certificate=true",
           "--http-proxy=","--https-proxy=","--all-proxy=","--dir="+str(DOWNLOADS),
           "--log="+str(OUT/"aria2.log"),"--log-level=notice","--input-file="+str(input_path)]
    env = {k:v for k,v in os.environ.items() if k.lower() not in {"http_proxy","https_proxy","all_proxy"}}
    start = time.monotonic()
    previous = 0
    def progress():
        nonlocal previous
        total = complete = 0
        for row in items:
            target = DOWNLOADS/row["name"]
            part = target.with_name(target.name+".part")
            p = target if target.exists() else part
            size = min(p.stat().st_size,row["bytes"]) if p.exists() else 0
            total += size
            control = part.with_name(part.name+".aria2")
            complete += int(size == row["bytes"] and not control.exists())
        if not previous:
            previous = total
        elapsed = max(time.monotonic()-start,0.01)
        status("downloading_archives",archive_bytes_downloaded=total,archive_bytes_total=sum(x["bytes"] for x in items),
               completed_parts=complete,parts=len(items),mean_new_MiB_s=round((total-previous)/2**20/elapsed,2),
               progress_note="one sequential connection per archive part")
    with (OUT/"aria2_console.log").open("a") as log:
        process = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
        save(OUT/"download_process.json", {"pid":process.pid,"started_utc":now(),"engine":"aria2c"})
        progress()
        while process.poll() is None:
            time.sleep(10)
            progress()
        if process.returncode:
            raise RuntimeError("aria2c failed with exit code "+str(process.returncode)+"; .part and .aria2 retained for resume")
    for row in pending:
        part = DOWNLOADS/(row["name"]+".part")
        control = part.with_name(part.name+".aria2")
        if not part.exists() or part.stat().st_size != row["bytes"] or control.exists():
            raise ValueError("Unfinished archive part: "+row["name"])
        part.replace(DOWNLOADS/row["name"])
    status("archives_downloaded",parts=len(items),archive_bytes=sum(x["bytes"] for x in items))

class JoinedParts(io.RawIOBase):
    """Seekable virtual concatenation of the officially numbered ZIP volumes."""
    def __init__(self,paths):
        super().__init__()
        self.paths = [Path(p) for p in paths]
        self.ends = [0]
        for p in self.paths:
            self.ends.append(self.ends[-1]+p.stat().st_size)
        self.handles = {}
        self.pos = 0
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos
    def seek(self,offset,whence=0):
        value = offset + (0 if whence == 0 else self.pos if whence == 1 else self.ends[-1])
        if value < 0: raise ValueError("Negative ZIP seek")
        self.pos = value
        return value
    def read(self,n=-1):
        remain = max(0,self.ends[-1]-self.pos)
        n = min(remain,n if n >= 0 else remain)
        parts = []
        while n:
            k = bisect.bisect_right(self.ends,self.pos)-1
            count = min(n,self.ends[k+1]-self.pos)
            handle = self.handles.get(k)
            if handle is None:
                handle = self.handles[k] = self.paths[k].open("rb")
            handle.seek(self.pos-self.ends[k])
            block = handle.read(count)
            if len(block) != count: raise OSError("Truncated split ZIP volume")
            parts.append(block); self.pos += count; n -= count
        return b"".join(parts)
    def close(self):
        for f in self.handles.values(): f.close()
        super().close()

def crc_file(path):
    value = 0
    with path.open("rb") as f:
        for block in iter(lambda:f.read(4*CHUNK),b""):
            value = zlib.crc32(block,value)
    return value & 0xffffffff

def extract(archive, stage, prefix=None, only_names=None, max_total=450*1024**3):
    entries = [i for i in archive.infolist() if not i.is_dir()]
    if only_names is not None:
        entries = [i for i in entries if i.filename in only_names]
        if {i.filename for i in entries} != set(only_names):
            raise ValueError("Required official ZIP metadata missing")
    if sum(i.file_size for i in entries) > max_total:
        raise ValueError("Unexpected uncompressed archive size")
    remaining = sum(i.file_size for i in entries if not (ROOT/i.filename).exists())
    if shutil.disk_usage(ROOT).free < remaining+10*1024**3:
        raise OSError("Not enough free space to extract archive")
    status(stage, completed_files=0,total_files=len(entries),uncompressed_bytes=sum(i.file_size for i in entries))
    verified = 0
    last = time.monotonic()
    for i in entries:
        rel = Path(i.filename)
        target = (ROOT/rel).resolve()
        if rel.is_absolute() or not target.is_relative_to(ROOT.resolve()) or stat.S_ISLNK(i.external_attr>>16):
            raise ValueError("Unsafe ZIP member")
        if prefix is not None and (not rel.parts or rel.parts[0] != prefix):
            raise ValueError("Unexpected archive root: "+i.filename)
        if target.exists() and target.stat().st_size == i.file_size and crc_file(target) == i.CRC:
            verified += 1
        else:
            target.parent.mkdir(parents=True,exist_ok=True)
            part = target.with_name(target.name+".extract.part")
            # ZIP streams must start at the member boundary for CRC verification.
            # Completed members are reused; interrupted individual members restart.
            with archive.open(i) as source,part.open("wb") as dest:
                copied = 0
                for block in iter(lambda:source.read(4*CHUNK),b""):
                    dest.write(block); copied += len(block)
                    if time.monotonic()-last > 15:
                        status(stage,completed_files=verified,total_files=len(entries),current_file=i.filename,
                               current_file_bytes=copied,current_file_total=i.file_size)
                        last=time.monotonic()
            if part.stat().st_size != i.file_size:
                raise ValueError("Incomplete extracted ZIP member")
            part.replace(target);verified += 1
        if time.monotonic()-last > 15:
            status(stage,completed_files=verified,total_files=len(entries));last=time.monotonic()
    save(OUT/(stage+"_crc.json"),{"checked_utc":now(),"files":verified,"crc32":"every ZIP member checked",
                                  "uncompressed_bytes":sum(i.file_size for i in entries)})

def audit_and_review():
    K = np.load(ROOT/"CameraKinect.npy",allow_pickle=False).reshape(-1)
    if len(K) != 4 or not np.isfinite(K).all(): raise ValueError("Invalid official camera intrinsics")
    splits = {}
    selections = []
    for split in ["train","valid","test"]:
        rows = list(csv.DictReader((ROOT/(split+"_annotation.txt")).open()))
        missing = []; unique = set()
        for row in rows:
            scene = "scene"+str(int(row["scene_id"]))
            frame = f'{int(row["frame_id"]):04d}'
            unique.add((scene,frame))
            for kind,suffix in [("rgb",".jpg"),("depth",".npy")]:
                path=ROOT/kind/split/scene/(frame+suffix)
                if not path.is_file(): missing.append(str(path.relative_to(ROOT)))
        splits[split]={"annotation_rows":len(rows),"unique_frames":len(unique),
                       "scenes":len({x[0] for x in unique}),"missing_files":len(missing)}
        if missing:
            save(OUT/"missing_files.json",missing)
            raise ValueError(f"{split}: {len(missing)} annotated input files missing")
        # First annotated frame in three distributed scene IDs, not selected by model quality.
        scenes = sorted({int(row["scene_id"]) for row in rows})
        for j in sorted({0,len(scenes)//2,len(scenes)-1}):
            row=next(x for x in rows if int(x["scene_id"])==scenes[j])
            selections.append((split,row))
    html = ['<meta charset="utf-8"><title>GFIE 完整数据下载检查</title>',
            '<style>body{font:18px sans-serif;background:#142035;color:#eee;margin:30px}img{max-width:100%}section{margin:30px 0}a{color:#9bd3ff}</style>',
            '<h1>GFIE：官方数据下载检查</h1><p>官方划分保留。图中为官方头框、眼点及目标点，不是模型预测；未训练，未确认每个目标标签的可靠性。深度展示保留有效/缺失，不填补空洞。</p>',
            '<pre>'+json.dumps(splits,ensure_ascii=False,indent=2)+'</pre>']
    cases = []
    for split,row in selections:
        scene="scene"+str(int(row["scene_id"]));frame=f'{int(row["frame_id"]):04d}'
        image=Image.open(ROOT/"rgb"/split/scene/(frame+".jpg")).convert("RGB")
        depth=np.load(ROOT/"depth"/split/scene/(frame+".npy"),allow_pickle=False)
        if depth.shape != (image.height,image.width):raise ValueError("GFIE RGB-D shape mismatch")
        valid=depth[np.isfinite(depth)&(depth>0)]
        marked=image.copy();draw=ImageDraw.Draw(marked)
        draw.rectangle([float(row[k]) for k in ["h_x_min","h_y_min","h_x_max","h_y_max"]],outline="#ff9c40",width=5)
        for xy,color in [([float(row["eye_u"]),float(row["eye_v"])],"#28e1ff"),
                         ([float(row["gaze_u"]),float(row["gaze_v"])],"#ffdf40")]:
            x,y=xy;draw.ellipse((x-12,y-12,x+12,y+12),outline=color,width=5)
        marked.thumbnail((960,540))
        low,high=np.percentile(valid,[5,95]) if valid.size else (0,1)
        display=np.nan_to_num(np.clip((depth-low)/max(high-low,1e-8),0,1),nan=0,posinf=0,neginf=0)
        display[~np.isfinite(depth)|(depth<=0)]=0
        dm=Image.fromarray((display*255).astype(np.uint8)).convert("RGB");dm.thumbnail((960,540))
        sheet=Image.new("RGB",(1920,590),"#142035");sheet.paste(marked,(0,50));sheet.paste(dm,(960,50))
        case_id=f"GFIE:{split}:{scene}:{frame}"
        ImageDraw.Draw(sheet).text((12,14),case_id+" | Official labels; RGB and depth; no prediction",fill="white")
        dst=OUT/"cases"/(split+"_"+scene+"_"+frame+".jpg");dst.parent.mkdir(parents=True,exist_ok=True)
        sheet.save(dst,quality=90)
        cases.append({"case_id":case_id,"depth_valid_fraction":float(valid.size/depth.size),
                      "review_image":str(dst.relative_to(OUT)),"human_review":"pending"})
        html.append(f'<section><h2>{case_id}</h2><p>有效深度 {valid.size/depth.size:.1%}</p><img src="{dst.relative_to(OUT)}"></section>')
    (OUT/"index.html").write_text("\n".join(html))
    save(OUT/"sample_decode_checks.json",{"cases":cases,"interpretation":"file and interface checks, not model evaluation"})
    save(OUT/"split_file_audit.json",{"intrinsics_fx_fy_cx_cy":K.tolist(),"splits":splits,"training_started":False})
    return splits

def main():
    os.umask(0o077)
    for path in [ROOT,OUT,DOWNLOADS]:path.mkdir(parents=True,exist_ok=True)
    if (OUT/"download_complete.json").exists():
        print("Previously completed GFIE; no duplicate download",flush=True);return
    items = make_manifest()
    download(items)
    status("downloaded_checking_archives")
    with zipfile.ZipFile(DOWNLOADS/"annotation_CameraKinect.zip") as z:
        extract(z,"extracting_metadata",only_names={"CameraKinect.npy","train_annotation.txt","valid_annotation.txt","test_annotation.txt"},max_total=16*CHUNK)
    with JoinedParts([DOWNLOADS/f"rgb{i:03d}.zip" for i in range(1,33)]) as stream:
        with zipfile.ZipFile(stream) as z: extract(z,"extracting_rgb",prefix="rgb",max_total=100*1024**3)
    with JoinedParts([DOWNLOADS/f"depth{i:03d}.zip" for i in range(1,36)]) as stream:
        with zipfile.ZipFile(stream) as z:
            extract(z,"extracting_nested_depth_zip",only_names={"depth.zip"},max_total=100*1024**3)
    with zipfile.ZipFile(ROOT/"depth.zip") as z:
        extract(z,"extracting_depth",prefix="depth")
    status("auditing_official_splits")
    splits = audit_and_review()
    completion={"completed_utc":now(),"root":str(ROOT),"archive_parts":len(items),
                "archive_bytes":sum(x["bytes"] for x in items),"splits":splits,
                "zip_member_crc_verified":True,"sample_rgbd_decode_checks":9,
                "review":str(OUT/"index.html"),"training_started":False,
                "human_label_quality_review":"pending","download_method":"official HTTPS, aria2 resumable, four direct connections",
                "archives_retained":True,"nested_depth_zip_retained":True}
    save(OUT/"download_complete.json",completion)
    status("complete",**completion)

if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        status("failed",error_type=type(error).__name__,error=str(error),
               note="Completed files, .part files and aria2 control files retained; rerun same script to resume.")
        traceback.print_exc()
        sys.exit(1)
