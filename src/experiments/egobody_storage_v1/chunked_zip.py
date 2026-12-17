"""Seekable byte-identical ZIP view over verified EOS chunks; no local ZIP reconstruction."""
import io,json,bisect,hashlib,os
from pathlib import Path
class ChunkedFile(io.RawIOBase):
 def __init__(self,index):
  super().__init__();self.index=index;self.parts=index["parts"];self.size=index["bytes"]
  self.starts=[p["offset"] for p in self.parts];self.pos=0;self.handles={}
  assert self.starts==[sum(x["bytes"] for x in self.parts[:i]) for i in range(len(self.parts))]
  assert sum(x["bytes"] for x in self.parts)==self.size
 def readable(self):return True
 def seekable(self):return True
 def tell(self):return self.pos
 def seek(self,offset,whence=0):
  p=offset if whence==0 else self.pos+offset if whence==1 else self.size+offset if whence==2 else -1
  if p<0:raise ValueError("invalid seek")
  self.pos=p;return p
 def read(self,n=-1):
  if self.pos>=self.size:return b""
  n=self.size-self.pos if n is None or n<0 else min(n,self.size-self.pos)
  out=[]
  while n:
   i=bisect.bisect_right(self.starts,self.pos)-1;p=self.parts[i]
   if i not in self.handles:self.handles[i]=Path(p["path"]).open("rb")
   f=self.handles[i];off=self.pos-p["offset"];f.seek(off);want=min(n,p["bytes"]-off)
   b=f.read(want)
   if len(b)!=want:raise IOError("Truncated EOS ZIP chunk "+p["path"])
   out.append(b);self.pos+=len(b);n-=len(b)
  return b"".join(out)
 def readinto(self,b):
  data=self.read(len(b));b[:len(data)]=data;return len(data)
 def close(self):
  for f in self.handles.values():f.close()
  self.handles={}
  super().close()
def verify_index(index):
 h=hashlib.sha256();total=0
 for p in index["parts"]:
  fpath=Path(p["path"]);assert fpath.stat().st_size==p["bytes"]
  sub=hashlib.sha256()
  with fpath.open("rb") as f:
   for b in iter(lambda:f.read(8*2**20),b""):sub.update(b);h.update(b);total+=len(b)
  assert sub.hexdigest()==p["sha256"],p["path"]
 assert total==index["bytes"] and h.hexdigest()==index["sha256"]
 return h.hexdigest()
def open_zip_source(path):
 p=Path(path)
 if p.exists():return p
 descriptor=p.with_name(p.name+".archive.json")
 o=json.loads(descriptor.read_text())
 return ChunkedFile(json.loads(Path(o["index"]).read_text()))
