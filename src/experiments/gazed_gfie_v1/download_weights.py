import concurrent.futures,hashlib,io,json,struct,time,urllib.request,zipfile,zlib
from pathlib import Path
R=Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project')
O=R/'models/gazed_official_v1'; E=R/'outputs/gazed_gfie_v1'
URL='https://ailb-web.ing.unimore.it/publicfiles/gbData/GazeD/checkpoints.zip'
SIZE=849967156
raw=(E/'zip_tail.bin').read_bytes(); base=SIZE-len(raw)
z=zipfile.ZipFile(io.BytesIO(raw))
infos=[i for i in z.infolist() if i.filename.endswith(('best_gfie.bin','pose_hrnet_w32_256x192.pth'))]
def get_range(a,b):
 req=urllib.request.Request(URL,headers={'Range':f'bytes={a}-{b}'})
 with urllib.request.urlopen(req,timeout=90) as res:
  assert res.status==206,(res.status,a,b)
  assert res.headers['Content-Range']==f'bytes {a}-{b}/{SIZE}'
  data=res.read()
 assert len(data)==b-a+1
 return data
records=[]
for i in infos:
 name=Path(i.filename).name; h=base+i.header_offset
 header=get_range(h,h+29); vals=struct.unpack('<4s5H3I2H',header); assert vals[0]==b'PK\x03\x04'
 start=h+30+vals[-2]+vals[-1]; N=i.compress_size
 folder=O/(name+'.parts'); folder.mkdir(exist_ok=True)
 chunk=1024*1024
 jobs=[(n,a,min(a+chunk-1,start+N-1)) for n,a in enumerate(range(start,start+N,chunk))]
 def task(job):
  n,a,b=job; f=folder/str(n)
  if f.exists() and f.stat().st_size==b-a+1:return n
  for retry in range(5):
   try:
    data=get_range(a,b); tmp=f.with_suffix('.tmp');tmp.write_bytes(data);tmp.replace(f);return n
   except Exception as ex:
    if retry==4:raise RuntimeError(f'range {n} failed {type(ex).__name__}')
    time.sleep(2)
 print('START',name,N,'chunks',len(jobs),flush=True)
 with concurrent.futures.ThreadPoolExecutor(max_workers=32) as ex:
  for count,n in enumerate(ex.map(task,jobs),1):
   if count%10==0:print('DOWNLOAD',name,count,'/',len(jobs),flush=True)
 dec=zlib.decompressobj(-15); crc=0; size=0; sha=hashlib.sha256();dest=O/name;temp=dest.with_suffix('.partial')
 with temp.open('wb') as out:
  for n,a,b in jobs:
   data=dec.decompress((folder/str(n)).read_bytes());out.write(data);sha.update(data);crc=zlib.crc32(data,crc);size+=len(data)
  data=dec.flush();out.write(data);sha.update(data);crc=zlib.crc32(data,crc);size+=len(data)
 assert dec.eof and size==i.file_size and crc==i.CRC,(name,size,i.file_size,crc,i.CRC)
 temp.replace(dest)
 records.append(dict(name=name,size=size,sha256=sha.hexdigest(),zip_crc32=hex(crc),source_member=i.filename,source_url=URL,compressed_size=N))
 (E/'weight_provenance.json').write_text(json.dumps(records,indent=2))
 print('VERIFIED',records[-1],flush=True)
print('DOWNLOAD_COMPLETE',flush=True)
