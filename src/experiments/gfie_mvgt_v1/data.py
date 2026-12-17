"""MVGT single-image adapter for GFIE: inherited four-fold splits and fixed denominators.
All returned 3D quantities are metres. Historical MVGT _m fields contain cm.
Shared six-view Pi3X / head-box DLT geometry; GT never enters load_input().
"""
import argparse,json,hashlib,time
from collections import Counter
from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np
ROOT=Path("/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project")
OUT=ROOT/"outputs/gfie_mvgt_v1"
DATA=OUT/"data"
FOLDS=("Commons","Kitchen","Lab","Shop")
SPLITS=("train","val","test")
TO_METRES=.01
INPUT_VERSION=1

def _sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()

def _read(path):
    with Path(path).open() as f:return [json.loads(l) for l in f if l.strip()]

def _json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+".tmp")
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n");tmp.replace(path)

def manifest_path(fold):
    if fold not in FOLDS:raise ValueError(fold)
    return ROOT/"outputs/direction_swap_v1"/fold/"manifest.jsonl"

@lru_cache(maxsize=4)
def _parents(fold):return _read(manifest_path(fold))

@lru_cache(maxsize=1)
def _gt():
    base=ROOT/"outputs/mvgt_preprocessed_full_v2"
    return ({r["sample_id"]:r for r in _read(base/"evaluation_only.jsonl")},
            {r["sample_id"]:r for r in _read(base/"labels2d.jsonl")})

def _point(v):
    if not v or not v.get("valid",False):return None
    x=np.asarray(v.get("xyz_m"),np.float64)
    return (x*TO_METRES).tolist() if x.shape==(3,) and np.isfinite(x).all() else None

def labels(row):
    """Supervision/evaluation only; must never be called by input code."""
    gt3,gt2=_gt();sid=row["sample_id"];i=row["view_index"]
    a=gt3.get(sid,{});b=gt2.get(sid,{})
    target=_point(a.get("target_3d"));eye=_point(a.get("eye_3d"))
    inside=bool(b["inout"][i]) if b.get("inout_valid",[False]*6)[i] else None
    rt=np.asarray(row["view"]["RT"],np.float64).copy();rt[:,3]*=TO_METRES
    return dict(target_world_m=target,gt_eye_world_m=eye,gt_evaluable=target is not None,
        target_camera_m=(rt[:,:3]@target+rt[:,3]).tolist() if target is not None else None,
        target_in_frame=inside,inout_valid=inside is not None,
        gt_uv_normalized=b.get("uv",[[0,0]]*6)[i],
        location_valid=bool(b.get("location_valid",[False]*6)[i]),
        gt_unavailable_reason=None if target is not None else "missing_or_invalid_3d_gt")
load_labels=labels

def records(fold,split=None):
    """ALL inherited camera records, including missing heads and other failures."""
    if split is not None and split not in SPLITS:raise ValueError(split)
    rows=[]
    for p in _parents(fold):
        if split is not None and p["split"]!=split:continue
        assert len(p["views"])==6
        for i,v in enumerate(p["views"]):
            r=dict(sample_id=p["sample_id"],camera_id=v["camera"],scene=p["scene"],
                subject=p["subject"],fold=fold,split=p["split"],view_index=i,view=v,
                image=v["image"],geometry_cache=p["cache_path"],
                condition_cache=str(ROOT/"outputs/mvgt_factorial_v1"/fold/"inputs"/
                    (p["sample_id"].replace("/","__")+".npz")),
                record_id=p["sample_id"]+"/"+v["camera"],
                input_geometry="shared six-view Pi3X and head-box multiview DLT eye",
                raw_coordinate_unit="cm",coordinate_unit="m")
            r.update(labels(r));rows.append(r)
    return rows

@lru_cache(maxsize=2)
def _geometry(path):
    with np.load(path,allow_pickle=False) as z:
        return {k:z[k] for k in ("K","RT","image_hw","depth_m","depth_valid")}

@lru_cache(maxsize=8)
def _eye(path):
    with np.load(path,allow_pickle=False) as z:return z["eye_xyz"].astype(np.float32)*TO_METRES

def _undistort_xy(xy,view,k):
    return cv2.undistortPoints(np.asarray(xy,np.float64).reshape(-1,1,2),
        np.asarray(view["K"],np.float64),np.asarray(view["distortion"],np.float64),
        P=np.asarray(k,np.float64)).reshape(-1,2)

def expanded_box(box):
    """Exact official sequential rule: left/top .10, right/bottom .11."""
    x1,y1,x2,y2=map(float,box)
    x1-=.1*abs(x2-x1);y1-=.1*abs(y2-y1)
    x2+=.1*abs(x2-x1);y2+=.1*abs(y2-y1)
    return np.array([x1,y1,x2,y2],np.float32)

def input_cache_path(row,size=448):
    return OUT/"data_inputs"/f"s{size}"/(row["sample_id"].replace("/","__")+"__"+row["camera_id"]+".npz")

def _uncached_input(row,size):
    """Reads ONLY camera metadata, frozen geometry, RGB and estimated eye."""
    view=row["view"];i=int(row["view_index"]);box=view.get("head_bbox_xyxy")
    if box is None:return None,"head_bbox_missing"
    box=np.asarray(box,np.float64)
    if box.shape!=(4,) or not np.isfinite(box).all() or box[2]<=box[0] or box[3]<=box[1]:
        return None,"head_bbox_invalid"
    if not Path(row["geometry_cache"]).exists():return None,"geometry_cache_missing"
    if not Path(row["condition_cache"]).exists():return None,"estimated_eye_cache_missing"
    a=_geometry(row["geometry_cache"]);eye=_eye(row["condition_cache"]).copy()
    if not np.isfinite(eye).all():return None,"estimated_eye_nonfinite"
    k=a["K"][i].astype(np.float64).copy();oldhw=a["image_hw"][i]
    k[0]*=size/oldhw[1];k[1]*=size/oldhw[0]
    expected_k=np.asarray(view["K"],np.float64).copy()
    expected_k[0]*=size/view["width"];expected_k[1]*=size/view["height"]
    if not np.allclose(k,expected_k,rtol=2e-6,atol=2e-5):
        return None,"cache_camera_intrinsics_mismatch"
    rt=a["RT"][i].astype(np.float64).copy();rt[:,3]*=TO_METRES
    eye_cam=rt[:,:3]@eye+rt[:,3]
    if not np.isfinite(eye_cam).all() or eye_cam[2]<=0:return None,"estimated_eye_behind_camera"
    depth=a["depth_m"][i].astype(np.float32)*TO_METRES
    valid=a["depth_valid"][i].astype(bool)&np.isfinite(depth)&(depth>0)
    if not valid.any():return None,"depth_no_valid_pixel"
    depth=np.where(valid,depth,0)
    if depth.shape!=(size,size):
        depth=cv2.resize(depth,(size,size),interpolation=cv2.INTER_NEAREST)
        valid=cv2.resize(valid.astype(np.uint8),(size,size),interpolation=cv2.INTER_NEAREST).astype(bool)
    raw=cv2.imread(view["image"],cv2.IMREAD_COLOR)
    if raw is None:return None,"rgb_unreadable"
    if raw.shape[:2]!=(view["height"],view["width"]):return None,"rgb_dimensions_mismatch"
    raw=cv2.cvtColor(raw,cv2.COLOR_BGR2RGB);dist=np.asarray(view["distortion"],np.float64)
    rgb=cv2.undistort(cv2.resize(raw,(size,size),interpolation=cv2.INTER_AREA),k,dist,None,k)
    corners=np.array([[box[0],box[1]],[box[2],box[1]],[box[0],box[3]],[box[2],box[3]]])
    pp=_undistort_xy(corners,view,k);corrected=np.r_[pp.min(0),pp.max(0)]
    if not np.isfinite(corrected).all():return None,"undistorted_head_bbox_nonfinite"
    expanded=expanded_box(corrected)
    origk=np.asarray(view["K"],np.float64)
    pp=_undistort_xy(corners,view,origk);fullbox=np.r_[pp.min(0),pp.max(0)]
    cropbox=expanded_box(fullbox)
    # Official GFIE explicitly truncates expanded float bbox to int before crop.
    x1,y1,x2,y2=[int(float(v)) for v in cropbox];width,height=x2-x1,y2-y1
    if width<=0 or height<=0 or width>4*view["width"] or height>4*view["height"]:
        return None,"head_crop_invalid"
    cropk=origk.copy();cropk[0,2]-=x1;cropk[1,2]-=y1
    mx,my=cv2.initUndistortRectifyMap(origk,dist,np.eye(3),cropk,(width,height),cv2.CV_32FC1)
    head=cv2.remap(raw,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
    return dict(rgb=rgb,head_rgb=head,depth_m=depth.astype(np.float32),depth_valid=valid,
        K=k.astype(np.float32),RT_m=rt.astype(np.float32),eye_camera_m=eye_cam.astype(np.float32),
        eye_world_m=eye.astype(np.float32),head_bbox_xyxy=corrected.astype(np.float32),
        head_bbox_expanded_xyxy=expanded,image_hw=np.array([size,size],np.int32),
        head_crop_expansion=np.array([.1,.1,.11,.11],np.float32)),None

def load_input(row,size=448,use_cache=True):
    """Return (input_dict,None) or (None,reason). Does not read any GT field."""
    path=input_cache_path(row,size)
    try:
        if use_cache and path.exists():
            with np.load(path,allow_pickle=False) as z:
                if int(z["input_version"])!=INPUT_VERSION:return None,"input_cache_version_mismatch"
                reason=str(z["failure_reason"])
                if reason:return None,reason
                return {k:z[k] for k in z.files if k not in ("input_version","failure_reason")},None
        return _uncached_input(row,size)
    except (OSError,ValueError,KeyError,cv2.error) as exc:
        return None,f"input_error:{type(exc).__name__}:{exc}"

def prepare():
    DATA.mkdir(parents=True,exist_ok=True)
    result=dict(status="complete",folds={},input_version=INPUT_VERSION,
        coordinate_unit="m",raw_to_metres=TO_METRES,
        unit_evidence=["factorial_inputs.POLICY.units=cm",
            "gaze_noise400_loso_v1.inputs.POLICY.units=cm",
            "Original camera-eye distance ~300 raw units becomes ~3m",
            "Cache _m and GT xyz_m suffixes are historical names, not SI units"],
        geometry="single image model; shared six-view Pi3X/head-box triangulated eye",
        denominator="all inherited camera test records with valid 3D GT; input failures retained",
        inherited_exclusions="C0400 train/val no_GT2D_location exclusions unchanged; no new filtering",
        source_sha256=_sha(__file__),
        label_source_sha256={n:_sha(ROOT/"outputs/mvgt_preprocessed_full_v2"/n)
                            for n in ("labels2d.jsonl","evaluation_only.jsonl")})
    test_keys=[]
    for fold in FOLDS:
        rows=records(fold);splits={s:[r for r in rows if r["split"]==s] for s in SPLITS}
        assert len({r["record_id"] for r in rows})==len(rows)
        assert all((r["scene"]==fold)==(r["split"]=="test") for r in rows)
        ids={s:{r["sample_id"] for r in v} for s,v in splits.items()}
        assert not(ids["train"]&ids["val"] or ids["train"]&ids["test"] or ids["val"]&ids["test"])
        result["folds"][fold]=dict(manifest_sha256=_sha(manifest_path(fold)),counts={
            s:dict(parent_samples=len(ids[s]),images=len(rs),gt_evaluable=sum(r["gt_evaluable"] for r in rs),
                target_in_frame=sum(r["target_in_frame"] is True for r in rs),
                target_out_frame=sum(r["target_in_frame"] is False for r in rs),
                target_frame_unknown=sum(r["target_in_frame"] is None for r in rs),
                head_bbox_missing=sum(r["view"].get("head_bbox_xyxy") is None for r in rs))
            for s,rs in splits.items()})
        for split,rs in splits.items():
            path=DATA/fold/(split+".jsonl");path.parent.mkdir(parents=True,exist_ok=True)
            tmp=path.with_name(path.name+".tmp")
            tmp.write_text("".join(json.dumps(r,allow_nan=False)+"\n" for r in rs));tmp.replace(path)
        test_keys += [r["record_id"] for r in splits["test"]]
    assert len(test_keys)==12900 and len(set(test_keys))==12900
    result["total_unique_test_images"]=len(test_keys)
    _json(OUT/"data_manifest.json",result);print(json.dumps(result,indent=2),flush=True)
    return result

def smoke():
    cv2.setNumThreads(1);cases=[]
    for fold in FOLDS:
        row=next(r for r in records(fold,"val") if r["view"].get("head_bbox_xyxy") is not None)
        x,reason=load_input(row,use_cache=False);assert x is not None,reason
        e=x["eye_world_m"];rt=x["RT_m"];k=x["K"]
        np.testing.assert_allclose(rt[:,:3]@e+rt[:,3],x["eye_camera_m"],atol=1e-6)
        np.testing.assert_allclose(rt[:,:3].T@(x["eye_camera_m"]-rt[:,3]),e,atol=1e-5)
        pix=k@x["eye_camera_m"];pix=pix[:2]/pix[2];assert np.isfinite(pix).all()
        assert not {"target_world_m","gt_eye_world_m","target_camera_m","gt_uv_normalized"}&set(x)
        poisoned={k:v for k,v in row.items() if k not in labels(row)}
        y,reason=load_input(poisoned,use_cache=False);assert reason is None
        assert all(np.array_equal(x[k],y[k]) for k in x),"GT removal changed inputs"
        cases.append(dict(fold=fold,record_id=row["record_id"],rgb_shape=list(x["rgb"].shape),
            head_shape=list(x["head_rgb"].shape),valid_depth_fraction=float(x["depth_valid"].mean()),
            depth_valid_m_quantiles=np.quantile(x["depth_m"][x["depth_valid"]],[0,.5,1]).tolist(),
            eye_camera_m=x["eye_camera_m"].tolist(),eye_pixel=pix.tolist(),GT_removed_input_identical=True))
    result=dict(status="passed",cases=cases,source_sha256=_sha(__file__))
    _json(OUT/"data_smoke.json",result);print(json.dumps(result,indent=2),flush=True);return result

def prepare_inputs(size=448,shard=0,shards=1,limit=None):
    cv2.setNumThreads(1)
    unique={r["record_id"]:r for f in FOLDS for r in records(f,"test")}
    rows=sorted(unique.values(),key=lambda r:r["record_id"])
    selected=[r for j,r in enumerate(rows) if (j//6)%shards==shard]
    if limit is not None:selected=selected[:limit]
    start=time.time();audit=[]
    for j,row in enumerate(selected):
        path=input_cache_path(row,size)
        if not path.exists():
            x,reason=load_input(row,size,use_cache=False)
            values=dict(input_version=np.int32(INPUT_VERSION),failure_reason=np.asarray(reason or ""))
            if x is not None:values.update(x)
            path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+".tmp")
            with tmp.open("wb") as fp:np.savez_compressed(fp,**values)
            tmp.replace(path)
        with np.load(path,allow_pickle=False) as z:reason=str(z["failure_reason"])
        audit.append(dict(record_id=row["record_id"],input_status="failed" if reason else "ready",
            failure_reason=reason or None,path=str(path)))
        if (j+1)%50==0:
            _json(OUT/f"data_prepare_s{size}_shard{shard:03}.json",dict(status="running",
                completed=j+1,total=len(selected),seconds=time.time()-start))
            print("DATA_PREPARE",shard,j+1,len(selected),round(time.time()-start,1),flush=True)
    summary=dict(status="complete",size=size,shard=shard,shards=shards,total=len(audit),
        failures=dict(Counter(r["failure_reason"] for r in audit if r["failure_reason"])),
        seconds=time.time()-start,source_sha256=_sha(__file__),records=audit)
    _json(OUT/f"data_prepare_s{size}_shard{shard:03}.json",summary)
    print("DATA_PREPARE_COMPLETE",shard,len(audit),summary["failures"],flush=True);return summary

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=["prepare","smoke","inputs"])
    p.add_argument("--size",type=int,default=448);p.add_argument("--shard",type=int,default=0)
    p.add_argument("--shards",type=int,default=1);p.add_argument("--limit",type=int)
    a=p.parse_args()
    if a.stage=="prepare":prepare()
    elif a.stage=="smoke":smoke()
    else:prepare_inputs(a.size,a.shard,a.shards,a.limit)
