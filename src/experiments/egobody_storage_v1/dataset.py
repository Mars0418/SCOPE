"""Project-local official EgoBody RGB-D and label reader; no Pi3X, EOS or old candidates required."""
from functools import lru_cache
from itertools import zip_longest
import math
from pathlib import Path
import json
import numpy as np
import cv2
from .common import DATA
from .feature_codec import load as load_feature
@lru_cache(maxsize=16)
def calibration(recording):return json.loads((DATA/"calibration"/(recording+".json")).read_text())
@lru_cache(maxsize=32)
def _rays(recording,camera,h,w):
 c=calibration(recording)["cameras"][camera]
 yy,xx=np.mgrid[:h,:w];uv=np.stack([xx,yy],-1).astype(np.float64)
 xy=cv2.undistortPoints(uv.reshape(-1,1,2),np.array(c["depth_K"]),np.array(c["depth_distortion"])).reshape(h,w,2)
 return np.concatenate([xy,np.ones((h,w,1))],-1)
def read_depth(row,camera):
 p=DATA/"raw"/row["exo_depth_members"][camera]
 d=cv2.imread(str(p),cv2.IMREAD_UNCHANGED)
 if d is None or d.dtype!=np.uint16 or d.ndim!=2:raise ValueError("invalid depth "+str(p))
 return d.astype(np.float32)*0.000125
def point_cloud(row,camera=None):
 """All valid depth pixels, float32 master Kinect XYZ metres; no sampling/voxel reduction."""
 cams=[camera] if camera else list(row["exo_depth_members"])
 chunks=[]
 for cam in cams:
  d=read_depth(row,cam);h,w=d.shape
  xyz=_rays(row["recording"],cam,h,w)*d[...,None]
  T=np.asarray(calibration(row["recording"])["cameras"][cam]["depth_to_master"])
  valid=np.isfinite(d)&(d>=.1)&(d<=8.)
  pts=xyz[valid]@T[:3,:3].T+T[:3,3]
  chunks.append(pts.astype(np.float32))
 return np.concatenate(chunks) if chunks else np.empty((0,3),np.float32)
def _annotation_json(path):
 """Read required annotation metadata without silently falling back to old labels."""
 try:
  value=json.loads(path.read_text())
 except (OSError,ValueError) as exc:
  raise RuntimeError(f"Cannot read EgoBody annotation metadata {path}: {exc}") from exc
 if not isinstance(value,dict):
  raise ValueError(f"Expected an object in {path}")
 return value

def _visibility_split(split):
 # Resolve once per iterator, not in a global cache: the pointer selects the current version.
 pointer=DATA/"VISIBILITY.json"
 spec=_annotation_json(pointer)
 if spec.get("status")!="complete" or not spec.get("rule_version"):
  raise ValueError(f"Incomplete visibility annotations: {pointer}")
 def path(value):
  p=Path(value)
  return (p if p.is_absolute() else DATA/p).resolve()
 try:
  root=path(spec["root"])
  sidecar=path(spec["splits"][split])
  completed=path(spec["completed"])
 except (KeyError,TypeError) as exc:
  raise ValueError(f"Invalid visibility pointer for {split}: {pointer}") from exc
 if sidecar.parent!=root or completed.parent!=root:
  raise ValueError(f"Visibility paths disagree with root: {pointer}")
 done=_annotation_json(completed)
 if done.get("status")!="complete":
  raise ValueError(f"Visibility completion not confirmed: {completed}")
 for key in ("samples","views"):
  if key not in spec or done.get(key)!=spec[key]:
   raise ValueError(f"Visibility completion {key} mismatch: {completed}")
 head_pointer=DATA/"HEAD_BOX.json"
 if head_pointer.exists():
  head=_annotation_json(head_pointer)
  if (head.get("status")!="complete" or head.get("version")!=spec["rule_version"]
      or path(head.get("visibility_root",""))!=root
      or path(head.get("visibility_pointer",""))!=pointer.resolve()):
   raise ValueError(f"HEAD_BOX and VISIBILITY disagree: {head_pointer}")
 if not sidecar.is_file():
  raise FileNotFoundError(f"Missing visibility split {split}: {sidecar}")
 labels=path(spec.get("labels_root",DATA/"labels"))/(split+".jsonl")
 return sidecar,spec["rule_version"],labels

def rows(split):
 """Yield project-current labels merged with the current VISIBILITY.json annotations.

 All original label fields are retained. New fields are views, frame_summary,
 visibility_rule_version and visibility_source. Head boxes use native undistorted
 pixels; head.input_valid is an input mask, target_inout is supervision only.
 Files are certified in the selected split sample order; mismatches fail, never truncate or
 drop samples. A partial iterator validates its consumed rows; exhaust it to check
 both files' lengths. No RGB, depth or semantic feature files are loaded here.
 """
 if split not in ("train","val","test"):
  raise ValueError(f"Unknown EgoBody split: {split!r}")
 sidecar,version,labels=_visibility_split(split)
 seen=set()
 with labels.open() as f,sidecar.open() as g:
  for number,(label_line,annotation_line) in enumerate(zip_longest(f,g),1):
   context=f"split={split} row={number} labels={labels} visibility={sidecar}"
   if label_line is None or annotation_line is None:
    raise ValueError(f"EgoBody label/visibility length mismatch: {context}")
   try:
    row=json.loads(label_line);annotation=json.loads(annotation_line)
   except ValueError as exc:
    raise ValueError(f"Invalid EgoBody JSON: {context}") from exc
   if not isinstance(row,dict) or not isinstance(annotation,dict):
    raise ValueError(f"Expected EgoBody row objects: {context}")
   sample_id=row.get("sample_id")
   context=f"sample_id={sample_id!r} {context}"
   if not isinstance(sample_id,str) or not sample_id or sample_id in seen:
    raise ValueError(f"Missing or duplicate EgoBody sample_id: {context}")
   seen.add(sample_id)
   for key in ("sample_id","recording","scene","room","frame","split"):
    if key not in row or key not in annotation or row[key]!=annotation[key]:
     raise ValueError(f"EgoBody visibility {key} mismatch: {context}")
   if (row["split"]!=split or annotation.get("rule_version")!=version
       or row.get("split_protocol_version")!=annotation.get("split_protocol_version")):
    raise ValueError(f"EgoBody visibility split/version mismatch: {context}")
   views=annotation.get("views")
   if not isinstance(views,dict) or set(views)!=set(row["exo_rgb_members"]):
    raise ValueError(f"EgoBody visibility camera set mismatch: {context}")
   for camera,view in views.items():
    try:
     head=view["head"]
     box=head["bbox_undistorted_xyxy_px"]
     valid=head["input_valid"]
     state=head["visibility"]
     target=view["target_inout"]
     effective=view["gaze_target"]["effective_in_frame"]
     image_wh=view["image_wh_px"]
     member=view["rgb_source"]["member"]
    except (KeyError,TypeError) as exc:
     raise ValueError(f"Incomplete EgoBody view {camera}: {context}") from exc
    if (type(valid) is not bool or state not in
        ("fully_visible","partially_visible","not_visible")
        or valid!=(state!="not_visible")
        or type(target) is not int or target not in (0,1)
        or type(effective) is not bool or target!=int(effective)
        or member!=row["exo_rgb_members"][camera]
        or not isinstance(image_wh,list) or len(image_wh)!=2
        or any(type(n) is not int or n<=0 for n in image_wh)
        or (box is None and valid)
        or (box is not None and
            (not isinstance(box,list) or len(box)!=4
             or any(type(x) not in (int,float) or not math.isfinite(x) for x in box)))):
     raise ValueError(f"Invalid EgoBody head/inout/RGB annotation for {camera}: {context}")
   if not isinstance(annotation.get("frame_summary"),dict):
    raise ValueError(f"Missing EgoBody frame_summary: {context}")
   additions=dict(views=views,frame_summary=annotation["frame_summary"],
                  visibility_rule_version=version,visibility_source=str(sidecar))
   if set(row)&set(additions):
    raise ValueError(f"EgoBody annotation would overwrite label fields: {context}")
   yield {**row,**additions}
@lru_cache(maxsize=1)
def feature_storage():
 p=DATA/"FEATURE_STORAGE.json"
 return json.loads(p.read_text()) if p.exists() else {}
def semantic_path(row):
 local=DATA/"siglip2"/row["recording"]/(str(row["frame"])+".sigz")
 if local.exists():return local
 root=feature_storage().get("recording_roots",{}).get(row["recording"])
 if root is None:return local
 return Path(root)/row["recording"]/(str(row["frame"])+".sigz")
def semantic(row):
 x,h=load_feature(semantic_path(row))
 expected={["master","sub_1","sub_2","sub_3","sub_4"].index(c) for c in row["exo_rgb_members"]}
 if not expected<=set(h["slots"]):raise FileNotFoundError("Missing SigLIP2 view(s) for "+row["sample_id"])
 return x,h
