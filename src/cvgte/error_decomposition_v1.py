"""Frozen-model diagnostic: coverage -> supervision -> ranking -> decoding.
No training, no test-driven threshold selection, no change to historical outputs.
Fixed sensitivity radii = 1%, 2%, 5% of input scene scale; NOT metres.
Nearest discrete candidate is NOT a lower bound on a weighted-mean prediction.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from . import direction_swap_experiment as ds
from . import a3_surface_experiment as a3
from . import a3_pseudo_experiment as pse
from . import semantic_study as ss
from .model import RayMarchingDecoder, target_distribution
from .training import read_jsonl, atomic_json, file_hash, seed_everything, label_arrays
from .geometry import unit

ROOT = ds.ROOT
OUT = ROOT / "outputs/error_decomposition_v1"
RADII = (.01, .02, .05)
SOURCES = ("A3_GT", "A3_pseudo", "S2_siglip512")
FOLDS = ("Commons", "Kitchen", "Lab", "Shop")

def target_components(pred, lab):
    uv, delta, valid = pred["uv"], pred["delta"], pred["valid"]
    mask = valid & lab["location_valid"].unsqueeze(-1)
    dist = (uv - lab["uv"].unsqueeze(-2)).square().sum(-1)
    a = torch.softmax((-dist / .01).masked_fill(~mask, -1e8), -1) * mask
    a = a / a.sum(-1, keepdim=True).clamp_min(1e-12)
    view_ok = mask.any(-1)
    q2d = a.sum(1) / view_ok.sum(1, keepdim=True).clamp_min(1)
    region = (q2d > .2 * q2d.amax(-1, keepdim=True)) & valid.any(1)
    full, good = target_distribution(uv, delta, valid, lab["uv"], lab["location_valid"])
    return dict(pure2d=q2d, full=full, region=region,
                valid=good, views=view_ok.sum(1))

def distribution_stats(prob, points, gt, distances, masks):
    mass = float(prob.sum())
    if mass <= 1e-9:
        return {"valid":False}
    p = prob / mass
    peak = int(p.argmax())
    mean = (p[:,None] * points).sum(0)
    ent = float(-(p * np.log(np.maximum(p,1e-12))).sum())
    result = dict(valid=True, mean_xyz=mean.tolist(),
        mean_error=float(np.linalg.norm(mean-gt)),
        argmax_error=float(distances[peak]), expected_candidate_error=float(p@distances),
        entropy=ent, effective_candidates=float(np.exp(ent)),
        near_mass={str(t):float(p[m].sum()) for t,m in zip(RADII,masks)})
    return result

def support(eye,direction,interval,gt):
    d = unit(direction)
    v = gt-eye
    ref = np.array([0.,1.,0.]) if abs(d[1]) <= .99 else np.array([1.,0.,0.])
    right = unit(np.cross(d,ref)); up=unit(np.cross(right,d))
    f=float(v@d); tan=np.tan(np.deg2rad(12.))
    cone=bool(f>0 and abs(v@right/f)<=tan and abs(v@up/f)<=tan)
    radius=float(np.linalg.norm(v))
    radial=bool(interval[0]<=radius<=interval[1])
    return dict(in_square_cone=cone, in_radial_interval=radial,
                in_continuous_support=cone and radial)

def label_batch(labels,ids,device):
    arr=[label_arrays(labels[s]) for s in ids]
    return {k:torch.from_numpy(np.stack([a[k] for a in arr])).to(device) for k in arr[0]}

def checkpoint(fold,name):
    if name=="A3_GT":
        return a3.run_dir(fold,42)/"best.pt"
    if name=="A3_pseudo":
        return pse.run_dir(fold,"A3_pseudo",42)/"best.pt"
    return ss.run_dir(fold,"A3_siglip2",42)/"best.pt"

def reference(fold,name):
    if name=="A3_GT":
        p=a3.OUT/fold/"seed42/evaluation/predictions_A3_surface.jsonl"
    elif name=="A3_pseudo":
        p=pse.OUT/fold/"seed42/evaluation/predictions_A3_pseudo.jsonl"
    else:
        p=ss.OUT/fold/"seed42/evaluation/predictions_A3_siglip2.jsonl"
    return {x["sample_id"]:x for x in read_jsonl(p)}

@torch.inference_mode()
def run(fold,limit=0):
    seed_everything(42)
    out=OUT/fold
    out.mkdir(parents=True,exist_ok=True)
    cfg=dict(fold=fold,seed=42,radii_scene_fraction=RADII,
        checkpoints={k:dict(path=str(checkpoint(fold,k)),sha256=file_hash(checkpoint(fold,k))) for k in SOURCES},
        no_training=True,GT3D="offline diagnostic only",
        splits=["val","test"],source_sha256=file_hash(Path(__file__)),
        limit=limit,semantic_note="S2 historical 512x384; not the new 448x448 configuration")
    atomic_json(out/"config.json",cfg)
    gt2=ds.train_labels()
    gt3={x["sample_id"]:x for x in read_jsonl(ds.V2/"evaluation_only.jsonl")}
    pseudo=pse.labels("A3_pseudo")
    models={}
    refs={}
    for name in SOURCES:
        c=torch.load(checkpoint(fold,name),map_location="cpu",weights_only=True)
        model=RayMarchingDecoder(**c["model_arguments"]).cuda().eval()
        model.load_state_dict(c["state_dict"])
        models[name]=model;refs[name]=reference(fold,name)
    rows=[r for r in ds.rows_for(fold) if r["split"] in ("val","test")]
    if limit:rows=rows[:limit]
    data=a3.Dataset(rows,"lookat_psi",None,42)
    data.set_epoch(0,False)
    records=[];replay_max={k:0. for k in SOURCES}
    record_path=out/("smoke_records.jsonl" if limit else "records.jsonl")
    tmp=record_path.with_suffix(".jsonl.tmp")
    with open(tmp,"w") as stream:
        for off in range(0,len(rows),4):
            idx=list(range(off,min(off+4,len(rows))))
            inp,_,ids=data.batch(idx,"cuda")
            outputs={k:models[k](inp) for k in ("A3_GT","A3_pseudo")}
            xin=dict(inp)
            xin["semantic"]=torch.from_numpy(np.stack([ss.store("siglip2",s)["semantic"] for s in ids])).cuda()
            outputs["S2_siglip512"]=models["S2_siglip512"](xin)
            q_gt=target_components(outputs["A3_GT"],label_batch(gt2,ids,"cuda"))
            q_ps=target_components(outputs["A3_GT"],label_batch(pseudo,ids,"cuda"))
            q={k:{a:v.cpu().numpy() for a,v in val.items()} for k,val in [("GT",q_gt),("pseudo",q_ps)]}
            for j,i in enumerate(idx):
                row=rows[i];sid=ids[j]
                points=inp["query_xyz_m"][j].cpu().numpy().astype(float)
                valid=outputs["A3_GT"]["valid"][j].any(0).cpu().numpy()
                assert valid.any()
                for name in SOURCES:
                    xyz=outputs[name]["gaze_xyz_m"][j].cpu().numpy()
                    assert np.isfinite(xyz).all()
                    assert np.array_equal(valid,outputs[name]["valid"][j].any(0).cpu().numpy())
                    if row["split"]=="test":
                        err=float(np.max(np.abs(xyz-refs[name][sid]["gaze_xyz"])))
                        replay_max[name]=max(replay_max[name],err)
                        assert err<.005,(sid,name,err)
                a=ds.scene_input(row,"lookat_psi")
                eye=a["eye_xyz_m"].astype(float);scale=float(a["scene_scale_m"])
                g=ds.valid_point(gt3.get(sid,{}).get("target_3d",{}))
                rec=dict(sample_id=sid,fold=fold,split=row["split"],
                    eye_method=row.get("eye_method"),head_views=sum(v["head_bbox_xyxy"] is not None for v in row["views"]),
                    target_gt_valid=g is not None,scene_scale=scale)
                if g is not None:
                    distance=np.linalg.norm(points-g[None],axis=-1)
                    nearest=int(np.where(valid,distance,np.inf).argmin())
                    masks=[(distance<=t*scale)&valid for t in RADII]
                    rec.update(support(eye,a["direction_world"],a["distance_interval_m"],g))
                    rec.update(nearest_all=float(distance.min()),
                        nearest_usable=float(distance[nearest]),
                        nearest_usable_normalized=float(distance[nearest]/scale),
                        near_count={str(t):int(m.sum()) for t,m in zip(RADII,masks)},
                        supervision={},prediction={})
                    for source in ("GT","pseudo"):
                        z=q[source];dct={"valid_views":int(z["views"][j]),
                            "loss_target_valid":bool(z["valid"][j]),
                            "ROI_keeps_nearest":bool(z["region"][j,nearest]),
                            "ROI_near_count":{str(t):int((z["region"][j]&m).sum()) for t,m in zip(RADII,masks)}}
                        for part in ("pure2d","full"):
                            dct[part]=distribution_stats(z[part][j].astype(float),points,g,distance,masks)
                        rec["supervision"][source]=dct
                    for name in SOURCES:
                        pred=outputs[name]
                        p=pred["probabilities"][j].cpu().numpy().astype(float)
                        assert np.isclose(p.sum(),1,atol=1e-5)
                        stats=distribution_stats(p,points,g,distance,masks)
                        xyz=pred["gaze_xyz_m"][j].cpu().numpy().astype(float)
                        stats["mean_error"]=float(np.linalg.norm(xyz-g))
                        stats["mean_xyz"]=xyz.tolist()
                        stats["nearest_candidate_probability_rank"]=int((p>p[nearest]).sum()+1)
                        k=min(10,int(valid.sum()))
                        ids_top=np.argsort(np.where(valid,p,-np.inf))[-k:]
                        stats["top10_nearest_error"]=float(distance[ids_top].min())
                        stats["argmax_minus_global"]=stats["argmax_error"]-stats["mean_error"]
                        uv=pred["reprojected_uv"][j].cpu().numpy()
                        cam=np.einsum("cij,j->ci",a["RT"][:,:,:3],xyz)+a["RT"][:,:,3]
                        stats["behind_camera_views"]=int((cam[:,2]<=0).sum())
                        stats["near_camera_plane_views"]=int((np.abs(cam[:,2])/scale<.001).sum())
                        stats["gaze_distance_from_input_eye"]=float(np.linalg.norm(xyz-eye))
                        rec["prediction"][name]=stats
                records.append(rec)
                stream.write(json.dumps(rec,allow_nan=False)+"\n")
            stream.flush()
            if off%100==0:
                atomic_json(out/"progress.json",dict(status="running",done=len(records),total=len(rows),replay_max=replay_max))
                print(fold,len(records),len(rows),flush=True)
    tmp.replace(record_path)
    atomic_json(out/("smoke.json" if limit else "done.json"),dict(status="complete",
        records=len(records),valid3d=sum(r["target_gt_valid"] for r in records),
        replay_max=replay_max,config=cfg,records_sha256=file_hash(record_path)))
    print("COMPLETE",fold,flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("fold",choices=FOLDS)
    p.add_argument("--limit",type=int,default=0)
    a=p.parse_args();run(a.fold,a.limit)

if __name__=="__main__":
    main()
