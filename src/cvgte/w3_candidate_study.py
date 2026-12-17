"""W3 fixed-five-ratio input audit and coverage diagnostics, no training or selection."""
import argparse,json
from pathlib import Path
from functools import lru_cache
import numpy as np
import torch
from torch.nn import functional as F
from . import w2_adaptive_cone as w2, direction_swap_experiment as ds
from . import w3_sampling as sampling
from .training import read_jsonl,atomic_json,file_hash
from .w_series import jsonl
from .model import camera_project,sample_maps

OUT=ds.ROOT/"outputs/W3_volume_surface_s2_v1"
FOLDS=w2.FOLDS
SOURCES=["w3_sampling.py","w3_candidate_study.py","w4_sampling_train.py","uniform_decode.py"]
def pool_path(fold,sid):return OUT/fold/"pools"/(sid.replace("/","__")+".npz")

@lru_cache(maxsize=128)
def pool(fold,sid):
    with np.load(pool_path(fold,sid)) as a:return {k:a[k] for k in a.files}

def input_mask(points,a):
    """Same depth/projection support as decoder; no annotation or predicted scores."""
    xyz=torch.from_numpy(np.asarray(points,np.float32))[None]
    tensor={k:torch.from_numpy(np.asarray(a[k]).copy())[None] for k in ("K","RT","image_hw","depth_m","depth_valid")}
    with torch.no_grad():
        uv,_,valid=camera_project(xyz,tensor["K"],tensor["RT"],tensor["image_hw"])
        depth=sample_maps(tensor["depth_m"][:,:,None],uv).squeeze(-1)
        valid &= torch.isfinite(depth)&(depth>0)
        b,c,h,w=tensor["depth_valid"].shape
        mask=F.grid_sample(tensor["depth_valid"].float().reshape(b*c,1,h,w),
            (2*uv-1).reshape(b*c,1,-1,2),mode="nearest",align_corners=False).reshape(b,c,-1)
        valid &= mask>.5
    return valid.any(1)[0].numpy()

def verify(fold,deep=False):
    parent=w2.verify(fold)
    p=json.loads((OUT/fold/"protocol.json").read_text())
    assert p["status"]=="complete"
    assert file_hash(w2.OUT/fold/"protocol.json")==p["parent_sha256"]
    assert p["manifest_sha256"]==parent["manifest_sha256"]
    for source,digest in p["source_sha256"].items():
        assert file_hash(ds.ROOT/source)==digest,"changed source "+source
    assert file_hash(OUT/fold/"input_audit.jsonl")==p["audit_sha256"]
    if deep:
        for sid,digest in p["pool_sha256"].items():
            assert file_hash(pool_path(fold,sid))==digest,"changed pool "+sid
    return p

def setup(fold):
    torch.set_num_threads(4)
    if (OUT/fold/"protocol.json").exists():
        verify(fold,True);return
    p=w2.verify(fold);rows=ds.rows_for(fold);audit=[];hashes={};failures=[]
    for i,row in enumerate(rows):
        sid=row["sample_id"];g,theta,*_=w2.table(fold)[sid]
        with np.load(row["cache_path"]) as a:
            scale=float(a["scene_scale_m"]);eye=a["eye_xyz_m"];interval=a["distance_interval_m"]
            surfaces,meta=sampling.surface_pool(a["proposal_cloud"],eye,g,theta,interval,scale)
            data=dict(surface=surfaces,eye=eye,direction=g,theta=np.float64(theta),
                      interval=interval,scale=np.float64(scale))
            checks={}
            for variant in sampling.RATIOS:
                pts,info=sampling.candidates(data,sid,variant)
                supported=input_mask(pts,a)
                info.update(valid_candidates=int(supported.sum()),unique_candidates=len(np.unique(pts,axis=0)))
                checks[variant]=info
                if not supported.any():failures.append(dict(sample_id=sid,variant=variant,reason="no_depth_supported_candidate"))
            path=pool_path(fold,sid);path.parent.mkdir(parents=True,exist_ok=True)
            if path.exists():
                with np.load(path) as existing:
                    assert all(np.array_equal(existing[k],v) for k,v in data.items()),"stale partial pool"
            else:
                with path.with_suffix(".tmp.npz").open("wb") as f:np.savez_compressed(f,**data)
                path.with_suffix(".tmp.npz").replace(path)
        hashes[sid]=file_hash(path)
        audit.append(dict(sample_id=sid,split=row["split"],**meta,variants=checks))
        if i%100==0:print("W3_SETUP",fold,i,len(rows),flush=True)
    jsonl(OUT/fold/"input_audit.jsonl",audit)
    jsonl(OUT/fold/"failures.jsonl",failures)
    if failures:raise RuntimeError("Input support failure; see failures.jsonl. No samples removed.")
    atomic_json(OUT/fold/"protocol.json",dict(status="complete",fold=fold,seed=42,ratios=sampling.RATIOS,
        candidate_budget=1200,voxel_fraction=sampling.VOXEL_FRACTION,parent_sha256=file_hash(w2.OUT/fold/"protocol.json"),
        manifest_sha256=p["manifest_sha256"],counts=p["counts"],GT_in_candidates=False,
        direction_and_theta="W2 unchanged",surface_source="same cached correspondence-filtered Pi3X proposal_cloud",
        volume_distribution="uniform Euclidean volume; Sobol solid-angle rejection and cubic radial CDF",
        shortfall_policy="unique surface voxels exhausted -> volume fill, explicitly audited",
        density_policy="voxel-balanced surface; no importance weighting; discrete softmax over 1200 candidates",
        source_sha256={"src/cvgte/"+s:file_hash(ds.ROOT/"src/cvgte"/s) for s in SOURCES},
        pool_sha256=hashes,audit_sha256=file_hash(OUT/fold/"input_audit.jsonl")))
    print("W3_SETUP_COMPLETE",fold,len(rows),flush=True)

def diagnose(fold):
    verify(fold,True);torch.set_num_threads(4)
    # 3D labels are read only AFTER input pools/protocol are complete; never select a ratio.
    labels={r["sample_id"]:r for r in read_jsonl(ds.V2/"evaluation_only.jsonl")}
    rows=[r for r in ds.rows_for(fold) if r["split"]=="test"]
    records=[]
    for row in rows:
        sid=row["sample_id"];target=ds.valid_point(labels.get(sid,{}).get("target_3d",{}))
        if target is None:continue
        a=ds.arrays(row["cache_path"]);p=pool(fold,sid);record=dict(sample_id=sid,variants={})
        for variant in sampling.RATIOS:
            pts,meta=sampling.candidates(p,sid,variant)
            d=np.linalg.norm(pts-target,axis=1);valid=input_mask(pts,a)
            near=float(d.min());near_valid=float(d[valid].min()) if valid.any() else None
            scale=float(p["scale"])
            record["variants"][variant]=dict(nearest_all_raw=near,nearest_valid_raw=near_valid,
                covered5_all=bool(near<=.05*scale),
                covered5_valid=bool(near_valid is not None and near_valid<=.05*scale),
                **meta)
        records.append(record)
    jsonl(OUT/fold/"coverage_test.jsonl",records)
    audit=read_jsonl(OUT/fold/"input_audit.jsonl")
    stats={}
    for variant in sampling.RATIOS:
        vals=[x["variants"][variant] for x in records]
        test_input=[x["variants"][variant] for x in audit if x["split"]=="test"]
        stats[variant]=dict(n=len(vals),nearest_all_raw=float(np.mean([x["nearest_all_raw"] for x in vals])),
            nearest_valid_raw=float(np.mean([x["nearest_valid_raw"] for x in vals])),
            covered5_all=float(np.mean([x["covered5_all"] for x in vals])),
            covered5_valid=float(np.mean([x["covered5_valid"] for x in vals])),
            surface_shortfall_fraction=float(np.mean([x["surface_shortfall"]>0 for x in test_input])),
            mean_actual_surface=float(np.mean([x["actual_surface"] for x in test_input])))
    atomic_json(OUT/fold/"coverage_summary.json",dict(status="complete",fold=fold,variants=stats,
        note="Locked diagnostic, no test/3D-based selection; W4 trains all five if authorized"))
    print("W3_DIAGNOSTIC_COMPLETE",fold,flush=True)

def aggregate():
    reports={f:json.loads((OUT/f/"coverage_summary.json").read_text()) for f in FOLDS}
    for f in FOLDS:verify(f)
    keys=["nearest_all_raw","nearest_valid_raw","covered5_all","covered5_valid",
          "surface_shortfall_fraction","mean_actual_surface"]
    macro={v:{k:float(np.mean([reports[f]["variants"][v][k] for f in FOLDS])) for k in keys} for v in sampling.RATIOS}
    atomic_json(OUT/"summary.json",dict(status="complete",folds=reports,macro=macro,
        ratio_selection="none; all five preregistered",prediction_metrics="Deferred to W4 training; coverage is NOT model accuracy"))
    lines=["# W3 候选覆盖诊断","",
        "*四折输入审计和候选覆盖诊断完成；未训练新模型。*","",
        "固定 W2 方向、视锥和P95；每样本1200点。空间均匀体积采样，表面为原Pi3X缓存点体素去重。",
        "表面不足时补空间点，实际比例单列；不重复点凑数。没有根据测试覆盖选配比。","",
        "| 空间:表面 | 最近候选(raw) | 5%覆盖(全部) | 5%覆盖(有效) | 表面不足样本比例 | 实际表面点均数 |",
        "|---|---:|---:|---:|---:|---:|"]
    for v,(ns,nf) in sampling.RATIOS.items():
        m=macro[v];lines.append(f"| {ns}:{nf} | {m['nearest_all_raw']:.4f} | {m['covered5_all']:.2%} | {m['covered5_valid']:.2%} | {m['surface_shortfall_fraction']:.2%} | {m['mean_actual_surface']:.1f} |")
    lines+=["","覆盖率不等于预测准确率；最终输出 global_mean/argmax 的比较由W4完成。"]
    (OUT/"report.md").write_text("\n".join(lines)+"\n")
    print("W3_COMPLETE",json.dumps(macro),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument("stage",choices=["run","aggregate"])
    p.add_argument("--fold",choices=FOLDS);a=p.parse_args()
    if a.stage=="aggregate":aggregate()
    elif a.fold:setup(a.fold);diagnose(a.fold)
    else:p.error("--fold required")
if __name__=="__main__":main()
