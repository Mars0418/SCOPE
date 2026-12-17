"""GAFA static transfer to MVGT; no target label is consumed by inference."""
import hashlib,json,os
from pathlib import Path
import numpy as np
ROOT=Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project')
OUT=ROOT/'outputs/gafa_mvgt_v1'
SRC=ROOT/'src/experiments/gafa_mvgt_v1'
OFFICIAL=ROOT/'third_party/gafa_official_v1'
FOLDS=['Commons','Kitchen','Lab','Shop']
WEIGHT=OFFICIAL/'models/weights/gazenet_GAFA.pth'
def readl(p):return [json.loads(s) for s in Path(p).read_text().splitlines() if s.strip()]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def atomic(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n');t.replace(p)
def writel(p,rows):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 t=p.with_suffix('.tmp');t.write_text(''.join(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n' for r in rows));t.replace(p)
def unit(v):
 v=np.asarray(v,dtype=np.float64);n=np.linalg.norm(v)
 if not np.isfinite(v).all() or n<1e-10:raise ValueError('nonfinite_or_zero_direction')
 return v/n
def angle(a,b):return float(np.degrees(np.arccos(np.clip(unit(a)@unit(b),-1,1))))
def crop_box(body,head):
 # Body annotations replace GAFA's OpenPose keypoint rectangle. Ensure the supplied
 # head lies inside the rectangle before applying GAFA's fixed expansion/aspect.
 x,y,w,h=map(float,body);x2,y2=x+w,y+h
 x,y,x2,y2=min(x,head[0]),min(y,head[1]),max(x2,head[2]),max(y2,head[3])
 w,h=x2-x,y2-y
 l,r,t,b=int(.2*w),int(.2*w),int(.15*h),int(.05*h)
 x,y,w,h=x-l,y-t,w+l+r,h+t+b
 if w<=h:x-=int(h-w)//2;w=h
 else:y-=int(w-h)//2;h=w
 # Official square -> portrait 256 x 192 center crop.
 diff=w-h*192/256;x+=diff//2;w-=diff
 return [int(round(x)),int(round(y)),int(round(x+w)),int(round(y+h))]
