"""Lossless float16 cache: byte shuffle + zstd; no precision or frame reduction."""
import io,json,struct,subprocess,hashlib
from pathlib import Path
import numpy as np
MAGIC=b"SIGZ1\0"
CAMERAS=["master","sub_1","sub_2","sub_3","sub_4"]
def encode(x,slots):
 assert x.dtype==np.float16 and x.shape==(5,1152,24,32)
 v=np.ascontiguousarray(x[slots]);raw=v.tobytes()
 shuffled=v.view(np.uint8).reshape(-1,2).T.copy().tobytes()
 h=dict(shape=list(v.shape),slots=list(map(int,slots)),dtype="<f2",raw_sha256=hashlib.sha256(raw).hexdigest(),codec="byteshuffle2-zstd9")
 meta=json.dumps(h,separators=(",",":")).encode()
 z=subprocess.run(["zstd","-q","-9","-T1","-c"],input=shuffled,stdout=subprocess.PIPE,check=True).stdout
 return MAGIC+struct.pack("<I",len(meta))+meta+z
def decode(data,padded=True):
 assert data.startswith(MAGIC)
 n=struct.unpack_from("<I",data,len(MAGIC))[0];k=len(MAGIC)+4
 h=json.loads(data[k:k+n]);b=subprocess.run(["zstd","-q","-d","-c"],input=data[k+n:],stdout=subprocess.PIPE,check=True).stdout
 raw=np.frombuffer(b,np.uint8).reshape(2,-1).T.copy().tobytes()
 assert hashlib.sha256(raw).hexdigest()==h["raw_sha256"]
 v=np.frombuffer(raw,dtype="<f2").reshape(h["shape"])
 if not padded:return v,h
 x=np.zeros((5,1152,24,32),np.float16);x[h["slots"]]=v
 return x,h
def load(path):return decode(Path(path).read_bytes())
