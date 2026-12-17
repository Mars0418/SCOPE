"""Input-only head/GaT conditioning and RGB visibility. No depth or gaze GT."""
from functools import lru_cache
import cv2
import numpy as np
import torch
from . import w6_surface_train as w6
from .model import camera_project
from .training import read_jsonl

@lru_cache(maxsize=4)
def direction_records(fold):
    return {x["sample_id"]:x for x in read_jsonl(w6.w2.w1.OUT/fold/"directions.jsonl")}

def local_frame(direction, RT):
    g=np.asarray(direction,float);g/=np.linalg.norm(g)
    ups=-np.asarray(RT,float)[:,1,:3]
    up=ups.mean(0);up=up-g*np.dot(up,g)
    if np.linalg.norm(up)<1e-6:
        alternatives=ups-(ups@g)[:,None]*g
        up=alternatives[np.argmax(np.linalg.norm(alternatives,axis=1))]
    if np.linalg.norm(up)<1e-6:raise ValueError("degenerate camera-relative frame")
    up/=np.linalg.norm(up);right=np.cross(g,up);right/=np.linalg.norm(right)
    up=np.cross(right,g)
    return np.stack([right,up,g],axis=-1).astype(np.float32)

def condition(row,fold):
    a=w6.ds.arrays(row["cache_path"]);d=direction_records(fold)[row["sample_id"]]
    frame=local_frame(d["direction_world"],a["RT"])
    uv=np.zeros((6,9,2),np.float32);pv=np.zeros((6,9),bool)
    head=np.zeros(6,bool);meta=np.zeros((6,10),np.float32)
    gat={x["camera_index"]:x for x in d["views"]}
    for v,view in enumerate(row["views"]):
        bbox=view.get("head_bbox_xyxy")
        if bbox is not None:
            box=np.asarray(bbox,float);lo,hi=box[:2],box[2:]
            if np.isfinite(box).all() and (hi>lo).all():
                grid=(np.arange(3)+.5)/3
                xx,yy=np.meshgrid(lo[0]+grid*(hi[0]-lo[0]),lo[1]+grid*(hi[1]-lo[1]))
                raw=np.stack([xx.ravel(),yy.ravel()],-1).astype(np.float64)
                K=np.asarray(view["K"],float)
                und=cv2.undistortPoints(raw[:,None,:],K,np.asarray(view["distortion"],float),P=K)[:,0]
                uv[v]=und/np.array([view["width"],view["height"]])
                pv[v]=np.isfinite(uv[v]).all(-1)&(uv[v]>=0).all(-1)&(uv[v]<=1).all(-1)
                head[v]=pv[v].any()
                meta[v,6:8]=(hi-lo)/np.array([view["width"],view["height"]])
        meta[v,8]=head[v]
        if v in gat:
            x=gat[v];meta[v,:3]=np.asarray(x["direction_world"])@frame
            meta[v,3]=np.log1p(x["raw_norm"]);meta[v,4:6]=[x["q_norm"],x["q_angle"]]
            meta[v,9]=1
    uv=np.nan_to_num(uv)
    return dict(eye_xyz=a["eye_xyz_m"].astype(np.float32),local_frame=frame,head_uv=uv,
        head_point_valid=pv,head_valid=head,head_metadata=meta)

def rgb_support(points,cache):
    if not len(points):return np.zeros(0,bool)
    t=lambda key:torch.from_numpy(np.asarray(cache[key]).copy())[None]
    with torch.no_grad():
        _,_,ok=camera_project(torch.from_numpy(np.asarray(points,np.float32))[None],
            t("K"),t("RT"),t("image_hw"))
    return ok.any(1)[0].numpy()
