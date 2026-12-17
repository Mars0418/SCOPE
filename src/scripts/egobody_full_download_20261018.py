"""EgoBody full official download; resumable Range transfers, credentials stdin only."""
import os,sys,json,time,shutil,threading,fcntl,zipfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import requests
ROOT=Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project')
OUT=ROOT/'outputs/egobody_full_download_20261018'
DEST=ROOT/'data/egobody_full/archives'
DEST.mkdir(parents=True,exist_ok=True)
lockfile=(OUT/'worker.lock').open('a')
fcntl.flock(lockfile,fcntl.LOCK_EX|fcntl.LOCK_NB)
auth=json.loads(sys.stdin.readline())
AUTH=(auth['username'],auth['password']);del auth
manifest=json.loads((OUT/'remote_manifest.json').read_text())
states={};lock=threading.Lock();start=time.time()
def dump(p,x):
 t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,indent=2));t.replace(p)
def update(name,**kw):
 with lock:
  states.setdefault(name,{}).update(kw)
  dump(OUT/'status.json',{'updated_unix':time.time(),'phase':'downloading',
   'total_bytes':sum(x['bytes'] for x in manifest),
   'files':states,'elapsed_seconds':time.time()-start,
   'destination':str(DEST),'credentials_persisted':False})
def transfer(item):
 name=item['url'].rsplit('/',1)[-1];size=item['bytes'];final=DEST/name
 part=DEST/(name+'.part');meta=DEST/(name+'.resume.json')
 expected={'bytes':size,'etag':item['etag'],'url':item['url']}
 if meta.exists() and json.loads(meta.read_text())!=expected:
  update(name,status='failed',error='Remote metadata differs; existing partial preserved');return
 dump(meta,expected)
 if final.exists():
  if final.stat().st_size!=size:
   update(name,status='failed',error='Existing final size mismatch; preserved');return
  update(name,status='complete',bytes=size,reused=True);return
 errors=0
 while True:
  offset=part.stat().st_size if part.exists() else 0
  if offset>size:
   update(name,status='failed',error='Partial size exceeds expected');return
  if offset==size:break
  if shutil.disk_usage(DEST).free<50*1024**3:
   update(name,status='blocked_disk',bytes=offset);time.sleep(60);continue
  headers={'Accept-Encoding':'identity','Range':f'bytes={offset}-','If-Range':item['etag']}
  try:
   with requests.get(item['url'],auth=AUTH,headers=headers,stream=True,timeout=(20,90)) as r:
    if r.status_code in (401,403):
     update(name,status='failed_auth',bytes=offset);return
    r.raise_for_status()
    if r.headers.get('ETag')!=item['etag']:raise ValueError('Remote ETag changed')
    if r.status_code!=206 or not r.headers.get('Content-Range','').startswith(f'bytes {offset}-'):
     raise ValueError('Server did not honor Range; partial preserved')
    update(name,status='downloading',bytes=offset)
    tick=time.time()
    with part.open('ab') as f:
     for data in r.iter_content(1024**2):
      if not data:continue
      if offset+len(data)>size:raise ValueError('Response exceeds expected size')
      f.write(data);offset+=len(data)
      if time.time()-tick>=5:
       f.flush();update(name,status='downloading',bytes=offset);tick=time.time()
       if shutil.disk_usage(DEST).free<50*1024**3:break
     f.flush();os.fsync(f.fileno())
    errors=0
   if offset<size:time.sleep(2)
  except (requests.RequestException,OSError) as e:
   errors+=1;update(name,status='retrying',bytes=part.stat().st_size if part.exists() else 0,error=type(e).__name__,consecutive_retries=errors)
   if errors>=100:update(name,status='failed',error='100 consecutive network errors');return
   time.sleep(min(60,errors*5))
  except ValueError as e:
   update(name,status='failed',error=str(e));return
 update(name,status='verifying',bytes=size)
 try:
  if name.endswith('.zip'):
   with zipfile.ZipFile(part) as z:
    bad=z.testzip()
    if bad:raise ValueError('ZIP CRC failed: '+bad)
  part.rename(final)
  update(name,status='complete',bytes=size,zip_crc_checked=name.endswith('.zip'))
 except Exception as e:update(name,status='failed_validation',error=str(e))
priority=['data_info_release.csv','data_splits.csv','calibrations.zip','kinect_cam_params.zip','egocentric_gaze.zip','scene_mesh.zip','egocentric_depth.zip','egocentric_color.zip','kinect_depth.zip','kinect_color.zip']
manifest.sort(key=lambda x:priority.index(x['url'].rsplit('/',1)[-1]) if x['url'].rsplit('/',1)[-1] in priority else 100+x['bytes']/1024**4)
for x in manifest:states[x['url'].rsplit('/',1)[-1]]={'status':'pending','expected_bytes':x['bytes'],'bytes':0}
with ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(transfer,manifest))
with lock:
 done=all(x['status']=='complete' for x in states.values())
 dump(OUT/'status.json',{'phase':'complete' if done else 'needs_attention','updated_unix':time.time(),'total_bytes':sum(x['bytes'] for x in manifest),'files':states,'destination':str(DEST)})
 if done:dump(OUT/'download_complete.json',{'completed_unix':time.time(),'files':len(manifest),'bytes':sum(x['bytes'] for x in manifest)})
