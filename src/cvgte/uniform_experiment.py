"""Isolated uniform/GT2D ablations. Gaze/eye 3D GT is read only by evaluation/audit."""
import argparse,copy,hashlib,json,os,shutil,time,traceback
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from .model import RayMarchingDecoder,camera_project
from .uniform_decode import gt2d_loss,decode_prediction,DECODE_METHODS
from .training import read_jsonl,atomic_json,file_hash,seed_everything,label_arrays
from .sampling import generate_queries,radial_interval
from .geometry import scene_scale
from .evaluation import metrics_for,valid_point,summary
ROOT=Path("/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project")
BASE=ROOT/"outputs/surface_sampling_gt_pi3x/full"
OLD=ROOT/"outputs/mvgt_preprocessed_full_v2"
OUT=ROOT/"outputs/uniform_gt_decode_v1"
SCENES=("Commons","Kitchen","Lab","Shop")
ARMS=("A0","A1","A2")
RADII=(.01,.02,.04,.08)

@lru_cache(maxsize=32)
def arrays(path):
    with np.load(path,allow_pickle=False) as a:return {k:a[k] for k in a.files}
@lru_cache(maxsize=2200)
def features(path):
    with np.load(path,allow_pickle=False) as a:return a["semantic"].copy()
def input_arrays(row):
    base=arrays(row.get("baseline_cache_path",row["cache_path"]))
    return dict(base,**arrays(row["cache_path"])) if "baseline_cache_path" in row else base
def manifest(arm):
    path=OUT/("A2_manifest.jsonl" if arm=="A2" else "manifest.jsonl")
    return read_jsonl(path)
def config():
    c=json.loads((BASE/"config.json").read_text())
    c.update(experiment="uniform_gt_decode_v1",supervision="GT2D_KL10_BCE1_NO_SURFACE_NO_ROI",
        sampling={"rays":25,"points_per_ray":48,"strategy":"uniform","train_jitter":True,"eval_jitter":False},
        decode_methods=list(DECODE_METHODS),radius_candidates=list(RADII),
        pseudo_supervision=False,GT3D_training=False,learned_fusion_implemented=False)
    c.pop("surface_temperature",None);c.pop("roi_threshold",None)
    return c
def setup():
    OUT.mkdir(parents=True,exist_ok=True)
    if not (OUT/"manifest.jsonl").exists():shutil.copy2(BASE/"manifest.jsonl",OUT/"manifest.jsonl")
    if not (OUT/"initial_state.pt").exists():shutil.copy2(BASE/"initial_state.pt",OUT/"initial_state.pt")
    rows=read_jsonl(OUT/"manifest.jsonl")
    atomic_json(OUT/"config.json",config())
    atomic_json(OUT/"protocol.json",{
        "counts":{s:sum(r["split"]==s for r in rows) for s in ("train","val","test")},
        "manifest_sha256":file_hash(OUT/"manifest.jsonl"),
        "initial_sha256":file_hash(OUT/"initial_state.pt"),
        "A0_checkpoint":str(BASE/"uniform/best.pt"),
        "seed":42,"test_scene":"Kitchen","units_verified":False,
        "GT_policy":"GT2D only training; no ROI/surface weighting. Eye/target3D eval only.",
        "selection":"Existing input cohort; no pseudo availability or GT cone containment filtering",
        "local_radius_selection":"A0 validation GT2D only; frozen before Kitchen evaluation",
        "A2_geometry":"Cached depth/semantics/GaT; P95 from replayed native Pi3X points when eye changes",
        "history_preserved":True})
    (OUT/"failures").mkdir(exist_ok=True)
    print("SETUP",len(rows),flush=True)

class Dataset:
    def __init__(self,rows,labels=None):
        self.rows=rows;self.labels=labels;self.epoch=0;self.jitter=False
    def set_epoch(self,epoch,jitter=False):self.epoch=epoch;self.jitter=jitter
    def batch(self,indices,device):
        items=[];targets=[];ids=[]
        for index in indices:
            r=self.rows[index];a=input_arrays(r)
            item={k:a[k] for k in ("K","RT","image_hw","scene_scale_m","depth_m","depth_valid")}
            item["semantic"]=features(r["feature_cache_path"])
            item["query_xyz_m"]=generate_queries(a,r["sample_id"],self.epoch,42,self.jitter)
            items.append(item);ids.append(r["sample_id"])
            if self.labels is not None:targets.append(label_arrays(self.labels[r["sample_id"]]))
        inp={k:torch.as_tensor(np.stack([v[k] for v in items]),device=device) for k in items[0]}
        lab={k:torch.as_tensor(np.stack([v[k] for v in targets]),device=device) for k in targets[0]} if targets else None
        return inp,lab,ids
def forward(model,inp):
    result=model(inp)
    result["projection_valid"]=camera_project(inp["query_xyz_m"],inp["K"],inp["RT"],inp["image_hw"])[2]
    return result

def prepare_scene(scene):
    from .relaxed_eyes import relaxed_eye
    from .reconstruction import JointPi3X
    import cv2
    dest=OUT/"A2_cache"/scene;dest.mkdir(parents=True,exist_ok=True)
    rows=[r for r in read_jsonl(OUT/"manifest.jsonl") if r["scene"]==scene]
    successful=[];failed=[];model=None
    eye_cfg=json.loads((ROOT/"src/configs/mvgt_train_v2.json").read_text())["eye_detection"]
    for r in rows:
        sid=r["sample_id"];p=dest/(sid.replace("/","__")+".npz")
        try:
            if not p.exists():
                base=arrays(r["cache_path"]);old=arrays(r["feature_cache_path"])
                eye,detail=relaxed_eye(r,old,eye_cfg)
                changed=not np.allclose(eye,base["eye_xyz_m"],rtol=0,atol=1e-5)
                scale=scene_scale(eye,base["RT"])
                replay=None
                if changed:
                    if model is None:model=JointPi3X()
                    images=[];Ks=[]
                    for v in r["views"]:
                        image=cv2.cvtColor(cv2.imread(v["image"]),cv2.COLOR_BGR2RGB)
                        k=np.asarray(v["K"],np.float32).copy()
                        k[0]*=448/v["width"];k[1]*=336/v["height"]
                        image=cv2.resize(image,(448,336),interpolation=cv2.INTER_AREA)
                        images.append(cv2.undistort(image,k,np.asarray(v["distortion"],float),None,k));Ks.append(k)
                    poses=np.tile(np.eye(4),(6,1,1));poses[:,:3]=base["RT"];poses=np.linalg.inv(poses)
                    geom=model.infer(np.stack(images),np.stack(Ks),poses)
                    align=geom["alignment"]
                    if align["camera_center_relative_rms"]>.1 or max(align["camera_rotation_error_degrees"])>10:
                        raise ValueError("native_replay_alignment_failed")
                    valid=geom["valid"]&np.isfinite(geom["points"]).all(-1)
                    interval=radial_interval(eye,geom["points"],valid,.03*scale,95)
                    reference=radial_interval(base["eye_xyz_m"],geom["points"],valid,
                        .03*float(base["scene_scale_m"]),95)
                    replay={"strict_p95_difference":float(reference[1]-base["distance_interval_m"][1]),
                        "alignment":align,"source":"same frozen six-view Pi3X native valid points"}
                    native=OUT/"native_geometry"/scene/(sid.replace("/","__")+".npz")
                    native.parent.mkdir(parents=True,exist_ok=True)
                    if not native.exists():
                        tmp=native.with_suffix(".tmp.npz")
                        np.savez_compressed(tmp,points=geom["points"].astype(np.float32),
                            valid=valid,confidence=geom["confidence"].astype(np.float16))
                        tmp.replace(native)
                    del geom;torch.cuda.empty_cache()
                else:
                    interval=base["distance_interval_m"].copy()
                detail.update(eye_changed=changed,native_replay=replay,strict_method=json.loads(str(old["eye_details_json"]))["method"])
                tmp=p.with_suffix(".tmp.npz")
                np.savez_compressed(tmp,eye_xyz_m=eye,scene_scale_m=np.float32(scale),
                    distance_interval_m=np.asarray(interval,np.float32),
                    eye_details_json=np.array(json.dumps(detail)))
                tmp.replace(p)
            value=dict(r,baseline_cache_path=r["cache_path"],cache_path=str(p))
            successful.append(value)
        except Exception as exc:
            failed.append({"sample_id":sid,"scene":scene,"error":str(exc),"traceback":traceback.format_exc()})
            print("PREPARE_FAILURE",sid,str(exc),flush=True)
        atomic_json(dest/"progress.json",{"ready":len(successful),"failed":len(failed),
            "expected":len(rows),"last":sid})
        if (len(successful)+len(failed))%10==0:
            print("PREPARE",scene,len(successful),len(failed),flush=True)
    (dest/"manifest.jsonl").write_text("".join(json.dumps(r)+"\n" for r in successful))
    (dest/"failures.jsonl").write_text("".join(json.dumps(r)+"\n" for r in failed))
    atomic_json(dest/"complete.json",{"ready":len(successful),"failed":len(failed),"expected":len(rows)})

def merge_a2():
    rows=[];fail=[]
    for scene in SCENES:
        d=OUT/"A2_cache"/scene
        rows+=read_jsonl(d/"manifest.jsonl");fail+=read_jsonl(d/"failures.jsonl")
    lookup={r["sample_id"]:r for r in rows}
    ordered=[lookup[r["sample_id"]] for r in read_jsonl(OUT/"manifest.jsonl") if r["sample_id"] in lookup]
    (OUT/"A2_manifest.jsonl").write_text("".join(json.dumps(r)+"\n" for r in ordered))
    atomic_json(OUT/"failures/A2_preprocessing.json",fail)
    atomic_json(OUT/"A2_cohort.json",{"counts":{s:sum(r["split"]==s for r in ordered) for s in ("train","val","test")},
        "failed":len(fail),"manifest_sha256":file_hash(OUT/"A2_manifest.jsonl"),
        "GT_used_for_preprocessing":False,"common_pairing_by":"sample_id"})
    print("MERGE_A2",len(ordered),len(fail),flush=True)

def model_for(arm):
    p=BASE/"uniform/best.pt" if arm=="A0" else OUT/arm/"best.pt"
    ckpt=torch.load(p,map_location="cpu",weights_only=True)
    model=RayMarchingDecoder(**ckpt["model_arguments"]).cuda()
    model.load_state_dict(ckpt["state_dict"]);model.eval()
    return model,ckpt

def smoke(arm):
    seed_everything(42)
    rows=[r for r in manifest(arm) if r["split"]=="train"][:8]
    labels={r["sample_id"]:r for r in read_jsonl(OLD/"labels2d.jsonl") if r["split"]=="train"}
    init=torch.load(OUT/"initial_state.pt",map_location="cpu",weights_only=True)
    model=RayMarchingDecoder(**init["model_arguments"]).cuda();model.load_state_dict(init["state_dict"])
    ds=Dataset(rows,labels);probe,lab,_=ds.batch(range(len(rows)),"cuda")
    optimizer=torch.optim.Adam(model.parameters(),lr=1e-4)
    with torch.no_grad():before=float(gt2d_loss(forward(model,probe),lab)[0])
    for step in range(12):
        ds.set_epoch(step+1,True);inp,gt,_=ds.batch(range(len(rows)),"cuda")
        optimizer.zero_grad();result=forward(model,inp);loss,_=gt2d_loss(result,gt);loss.backward()
        if not torch.isfinite(loss) or any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
            raise RuntimeError("nonfinite_smoke")
        optimizer.step()
    with torch.no_grad():after=float(gt2d_loss(forward(model,probe),lab)[0])
    d=OUT/arm;d.mkdir(exist_ok=True)
    atomic_json(d/"smoke.json",{"samples":len(rows),"steps":12,"before":before,"after":after,
        "probability_sum_error":float((result["probabilities"].sum(-1)-1).abs().max()),
        "GT2D_only":True})
    if after>=before:raise RuntimeError("smoke_loss_not_decreased")
    print("SMOKE",arm,before,after,flush=True)

def epoch(model,dataset,order,optimizer=None):
    model.train(optimizer is not None);total=0.;count=0;detail={}
    for offset in range(0,len(order),8):
        indices=order[offset:offset+8];inp,lab,_=dataset.batch(indices,"cuda")
        if optimizer:optimizer.zero_grad()
        result=forward(model,inp);loss,terms=gt2d_loss(result,lab)
        if not torch.isfinite(loss):raise RuntimeError("nonfinite_training_loss")
        if optimizer:
            loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                raise RuntimeError("nonfinite_training_gradient")
            optimizer.step()
        n=len(indices);total+=float(loss.detach())*n;count+=n
        for k,v in terms.items():detail[k]=detail.get(k,0.)+float(v.detach())*n
    return {"loss":total/max(count,1),**{k:v/max(count,1) for k,v in detail.items()}}

def train(arm):
    if arm not in ("A1","A2"):raise ValueError("A0 must not be retrained")
    seed_everything(42);d=OUT/arm;d.mkdir(exist_ok=True)
    if (d/"run.json").exists() and json.loads((d/"run.json").read_text())["status"]=="complete":return
    smoke(arm);seed_everything(42)
    labels={r["sample_id"]:r for r in read_jsonl(OLD/"labels2d.jsonl") if r["split"] in ("train","val")}
    rows=manifest(arm);tr=[r for r in rows if r["split"]=="train"];va=[r for r in rows if r["split"]=="val"]
    if not tr or not va:raise RuntimeError("empty_training_or_validation")
    td,vd=Dataset(tr,labels),Dataset(va,labels)
    init=torch.load(OUT/"initial_state.pt",map_location="cpu",weights_only=True)
    model=RayMarchingDecoder(**init["model_arguments"]).cuda();model.load_state_dict(init["state_dict"])
    opt=torch.optim.Adam(model.parameters(),lr=1e-4)
    best=float("inf");bad=0;history=[];first=1;started=time.time()
    if (d/"last.pt").exists():
        c=torch.load(d/"last.pt",map_location="cpu",weights_only=True)
        model.load_state_dict(c["state_dict"]);opt.load_state_dict(c["optimizer"])
        best,bad,history,first=c["best"],c["bad"],c["history"],c["epoch"]+1
    elapsed=history[-1]["seconds"] if history else 0.
    for e in range(first,101):
        order=np.random.default_rng(42+e).permutation(len(tr));td.set_epoch(e,True);vd.set_epoch(0,False)
        a=epoch(model,td,order,opt)
        with torch.no_grad():b=epoch(model,vd,np.arange(len(va)))
        entry={"epoch":e,"train":a,"val":b,"seconds":elapsed+time.time()-started,
            "order_sha256":hashlib.sha256("\n".join(tr[i]["sample_id"] for i in order).encode()).hexdigest()}
        history.append(entry);print(json.dumps(entry),flush=True)
        c={"state_dict":model.state_dict(),"model_arguments":init["model_arguments"],"arm":arm,
            "source":"GT2D_only_no_surface_no_ROI","epoch":e,"val_loss":b["loss"],"config":config(),
            "initial_sha256":file_hash(OUT/"initial_state.pt"),
            "manifest_sha256":file_hash(OUT/("A2_manifest.jsonl" if arm=="A2" else "manifest.jsonl"))}
        if b["loss"]<best:
            best,bad=b["loss"],0
            torch.save(c,d/"best.pt.tmp");(d/"best.pt.tmp").replace(d/"best.pt")
        else:bad+=1
        c.update(optimizer=opt.state_dict(),best=best,bad=bad,history=history)
        torch.save(c,d/"last.pt.tmp");(d/"last.pt.tmp").replace(d/"last.pt")
        atomic_json(d/"history.json",history)
        atomic_json(d/"run.json",{"status":"training","arm":arm,"epoch":e,"best_validation_loss":best,
            "seconds":entry["seconds"],"train_samples":len(tr),"val_samples":len(va),"seed":42})
        if bad>=10:break
    r=json.loads((d/"run.json").read_text());r["status"]="complete";atomic_json(d/"run.json",r)

def choose_radius():
    if (OUT/"radius_selection.json").exists():return
    seed_everything(42);model,ckpt=model_for("A0")
    rows=[r for r in manifest("A0") if r["split"]=="val"]
    labels={r["sample_id"]:r for r in read_jsonl(OLD/"labels2d.jsonl") if r["split"]=="val"}
    ds=Dataset(rows);errors={str(r):[] for r in RADII}
    with torch.no_grad():
        for offset in range(0,len(rows),8):
            inds=list(range(offset,min(offset+8,len(rows))));inp,_,ids=ds.batch(inds,"cuda");p=forward(model,inp)
            for radius in RADII:
                uv=decode_prediction(p,inp,"local_mean",radius)["reprojected_uv"].cpu().numpy()
                for b,sid in enumerate(ids):
                    gt=labels[sid];m=np.asarray(gt["location_valid"],bool)
                    errors[str(radius)]+=np.linalg.norm(uv[b,m]-np.asarray(gt["uv"])[m],axis=-1).tolist()
    score={r:summary(v) for r,v in errors.items()}
    chosen=min(RADII,key=lambda r:(score[str(r)]["mean"],r))
    atomic_json(OUT/"radius_selection.json",{"chosen_fraction":chosen,"candidates":score,
        "selected_by":"A0 validation mean normalized 2D error; ties choose smaller radius",
        "test_GT_used":False,"A0_epoch":ckpt["epoch"],"validation_samples":len(rows)})
    print("RADIUS",chosen,score,flush=True)

def evaluate_arm(arm):
    seed_everything(42);choose_radius()
    radius=json.loads((OUT/"radius_selection.json").read_text())["chosen_fraction"]
    model,ckpt=model_for(arm);rows=[r for r in manifest(arm) if r["split"]=="test"];ds=Dataset(rows)
    gt2={r["sample_id"]:r for r in read_jsonl(OLD/"labels2d.jsonl") if r["split"]=="test"}
    gt3={r["sample_id"]:r for r in read_jsonl(OLD/"evaluation_only.jsonl")}
    dest=OUT/arm/"evaluation";dest.mkdir(parents=True,exist_ok=True)
    hist=json.loads((BASE/"evaluation/gallery.json").read_text())["selection"]
    selected={x[1] for x in hist};preds={m:[] for m in DECODE_METHODS};fail=[];normalization=0.
    with torch.no_grad():
        for index,row in enumerate(rows):
            sid=row["sample_id"]
            try:
                inp,_,_=ds.batch([index],"cuda");p=forward(model,inp)
                normalization=max(normalization,float((p["probabilities"].sum(-1)-1).abs().max()))
                decoded={m:decode_prediction(p,inp,m,radius) for m in DECODE_METHODS}
                target=valid_point(gt3.get(sid,{}).get("target_3d",{}))
                eye_gt=valid_point(gt3.get(sid,{}).get("eye_3d",{}))
                for m,res in decoded.items():
                    xyz=res["gaze_xyz_m"][0].cpu().numpy();uv=res["reprojected_uv"][0].cpu().numpy()
                    if not np.isfinite(xyz).all() or not np.isfinite(uv).all():raise ValueError("nonfinite_decoded_output")
                    angle=None
                    if target is not None and eye_gt is not None:
                        a,b=xyz-eye_gt,target-eye_gt
                        if min(np.linalg.norm(a),np.linalg.norm(b))>1e-10:
                            angle=float(np.rad2deg(np.arccos(np.clip(a@b/np.linalg.norm(a)/np.linalg.norm(b),-1,1))))
                    views=[]
                    for c,v in enumerate(row["views"]):
                        gt=gt2[sid];valid=bool(gt["location_valid"][c]);tuv=gt["uv"][c]
                        views.append({"camera":v["camera"],"predicted_uv":uv[c].tolist(),
                            "predicted_camera_z":float(res["camera_z"][0,c]),"gt_uv":tuv if valid else None,
                            "distance_2d":float(np.linalg.norm(uv[c]-tuv)) if valid else None,
                            "inout_probability":float(res["inout_probability"][0,c]),
                            "inout_gt":gt["inout"][c],"inout_valid":bool(gt["inout_valid"][c]),
                            "head_visible":v["head_bbox_xyxy"] is not None})
                    preds[m].append({"sample_id":sid,"scene":row["scene"],"source":arm+"/"+m,
                        "gaze_xyz":xyz.tolist(),"estimated_eye_xyz":input_arrays(row)["eye_xyz_m"].tolist(),
                        "target_gt_xyz":target.tolist() if target is not None else None,
                        "distance_3d":float(np.linalg.norm(xyz-target)) if target is not None else None,
                        "angle_degrees":angle,"local_count":int(res["local_count"][0]),
                        "local_mass":float(res["local_mass"][0]),"views":views})
                if sid in selected:
                    d=OUT/"probability_cases"/arm;d.mkdir(parents=True,exist_ok=True)
                    np.savez_compressed(d/(sid.replace("/","__")+".npz"),
                        points=inp["query_xyz_m"][0].cpu().numpy(),probabilities=p["probabilities"][0].cpu().numpy(),
                        K=inp["K"][0].cpu().numpy(),RT=inp["RT"][0].cpu().numpy(),
                        scene_scale=inp["scene_scale_m"][0].cpu().numpy())
            except Exception as exc:
                fail.append({"sample_id":sid,"error":str(exc),"traceback":traceback.format_exc()})
            if (index+1)%50==0:print("EVALUATE",arm,index+1,len(fail),flush=True)
    for m,r in preds.items():(dest/("predictions_"+m+".jsonl")).write_text("".join(json.dumps(x)+"\n" for x in r))
    result={"arm":arm,"methods":{m:metrics_for(r,"raw_calibration_unit") for m,r in preds.items()},
        "checkpoint_epoch":ckpt["epoch"],"radius_fraction":radius,"failures":fail,
        "probability_sum_max_error":normalization,"test_expected":len(rows),
        "3D_GT_training":False,"inout_gate_recomputed":True,"test_scene":"Kitchen"}
    if arm=="A0":
        old={r["sample_id"]:r for r in read_jsonl(BASE/"evaluation/predictions_uniform.jsonl")}
        diff=[np.linalg.norm(np.asarray(r["gaze_xyz"])-old[r["sample_id"]]["gaze_xyz"]) for r in preds["global_mean"]]
        result["historical_global_max_difference"]=max(diff) if diff else None
        if diff and max(diff)>1e-3:raise RuntimeError("A0_global_does_not_reproduce_history")
    atomic_json(dest/"metrics.json",result);print("METRICS",arm,json.dumps(result["methods"]),flush=True)

def eye_audit():
    gt={r["sample_id"]:r for r in read_jsonl(OLD/"evaluation_only.jsonl")}
    report={}
    for arm in ("A1","A2"):
        details=[]
        for r in manifest(arm):
            a=input_arrays(r)
            if arm=="A1":
                old=arrays(r["feature_cache_path"]);info=json.loads(str(old["eye_details_json"]))
                errors=np.asarray(old["eye_reprojection_error_px"],float)
            else:
                info=json.loads(str(a["eye_details_json"]));errors=np.asarray(info["eye_reprojection_error_px"],float)
            view_count=sum(v["head_bbox_xyxy"] is not None for v in r["views"])
            detected=sum("landmarks_full_undistorted" in d for d in info["detections"])
            candidates=sum(bool(d.get("accepted")) for d in info["detections"])
            gcount=len(info["triangulation_views"]) if info["method"]=="retinaface_two_eye_triangulation" else 0
            eye=valid_point(gt.get(r["sample_id"],{}).get("eye_3d",{}))
            details.append({"sample_id":r["sample_id"],"split":r["split"],"head_views":view_count,
                "detected_views":detected,"candidate_views":candidates,"geometry_views":gcount,
                "method":info["method"],"fallback_reason":info.get("fallback_reason"),
                "reprojection_mean_px":float(np.mean(errors)),
                "eye_gt_distance":float(np.linalg.norm(a["eye_xyz_m"]-eye)) if eye is not None else None,
                "eye_changed":info.get("eye_changed",False)})
        total=len(details);heads=sum(r["head_views"] for r in details)
        report[arm]={"samples":total,"head_views":heads,
            "detection_pass_rate":sum(r["detected_views"] for r in details)/max(heads,1),
            "candidate_pass_rate":sum(r["candidate_views"] for r in details)/max(heads,1),
            "geometry_pass_rate":sum(r["geometry_views"] for r in details)/max(heads,1),
            "triangulated_samples":sum(r["method"]=="retinaface_two_eye_triangulation" for r in details),
            "fallback_samples":sum(r["method"]=="head_box_fallback" for r in details),
            "eye_changed_samples":sum(r["eye_changed"] for r in details),
            "reprojection_px":summary([r["reprojection_mean_px"] for r in details]),
            "eye_gt_distance":summary([r["eye_gt_distance"] for r in details if r["eye_gt_distance"] is not None])}
        (OUT/("eye_audit_"+arm+".jsonl")).write_text("".join(json.dumps(r)+"\n" for r in details))
    atomic_json(OUT/"eye_audit.json",{"arms":report,"GT_used_only_for_evaluation":True,
        "pass_rate_is_not_accuracy":True})
    print("EYE_AUDIT",json.dumps(report),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument("stage",choices=["setup","prepare","merge","smoke","train","radius","evaluate","eye_audit"])
    p.add_argument("--arm",choices=ARMS,default="A0");p.add_argument("--scene",choices=SCENES);args=p.parse_args()
    if args.stage=="setup":setup()
    elif args.stage=="prepare":prepare_scene(args.scene)
    elif args.stage=="merge":merge_a2()
    elif args.stage=="smoke":smoke(args.arm)
    elif args.stage=="train":train(args.arm)
    elif args.stage=="radius":choose_radius()
    elif args.stage=="evaluate":evaluate_arm(args.arm)
    elif args.stage=="eye_audit":eye_audit()
if __name__=="__main__":main()
