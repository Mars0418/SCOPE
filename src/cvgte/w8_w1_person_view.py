"""W8: original W1 candidates/GT2D target, with W7 person-view scorer."""
import argparse,json,time,hashlib
from pathlib import Path
from functools import lru_cache
from collections import Counter
import numpy as np
import torch
from . import direction_swap_experiment as ds,w2_adaptive_cone as w2,semantic_study as ss
from . import surface_wse as sw
from .model_w7_person_view import PersonViewScorer
from . import w7_inputs
from .w8_gt2d_supervision import distribution_loss,run_epoch,legacy_geometry
from . import w_series as w1
from .training import loss_parameters
from . import w5_surface_train as w5
from . import w6_surface_train as parent6
from .uniform_decode import decode_prediction
from .w3_candidate_study import input_mask
from .w_series import jsonl,state_hash
from .training import read_jsonl,atomic_json,file_hash,seed_everything
from .evaluation import metrics_for
ROOT=ds.ROOT
OUT=ROOT/"outputs/W8_W1_person_view_v1"
SEED=42
FOLDS=w2.FOLDS
METHODS=("global_mean","argmax")
POLICY=dict(parent="W1",scorer_from="W7",training_seeds=[42,43],budget=1200,
    direction="W1 unchanged",cone="fixed square +/-12 degrees",radial_filter="original W1 near/P95 unchanged",
    training_candidates="original W1 25 rays x48 surface_mixed, epoch jitter retained, candidate seed42",
    loss="exact original W1 GT2D ROI x surface KL10+BCE; no GT3D enters training",
    depth_inputs=False,depth_in_supervision_only=True,
    target_support="legacy W1 depth-valid projection support, detached and independent of scorer",
    prediction_support="W7 RGB forward/in-frame support; removal of scorer depth mask is part of scorer transplant",
    model="identical W7 PersonViewScorer 128D 4-head, no neighborhood",
    candidate_seed=42,split_policy="original four folds; train seed changes init/order, not candidate seed",
    primary_decoder="global_mean",secondary_decoder="argmax on same probabilities",
    validation="original GT2D validation KL10+BCE; no test selection",
    checkpoint_initialization="fresh W7 architecture; not W7 best finetune",
    caveat="scorer transplant includes head conditioning and removal of depth scoring/mask, not pure attention ablation")

SOURCES=["w8_w1_person_view.py","w8_gt2d_supervision.py","w6_surface_train.py","w6_supervision.py","w5_surface_train.py","w7_person_view_train.py","w7_inputs.py","model_w7_person_view.py","model_xyz_geometry.py","model_xyz.py","model_surface_masked.py","surface_wse.py","wse_surface.cpp",
    "w3_sampling.py","w3_candidate_study.py","uniform_decode.py","model.py","training.py",
    "semantic_study.py","direction_swap_experiment.py","evaluation.py","w_series.py","w2_adaptive_cone.py"]
def run_dir(fold):return OUT/fold/f"seed{SEED}"/"W8"
def candidate_path(fold,sid):return OUT/fold/"candidates"/(sid.replace("/","__")+".npz")
def source_hashes():
    result={"src/cvgte/"+n:file_hash(ROOT/"src/cvgte"/n) for n in SOURCES}
    result[str(sw.LIB.relative_to(ROOT))]=file_hash(sw.LIB)
    result.update({str(p.relative_to(ROOT)):file_hash(p) for p in (ROOT/"src/third_party/cyCodeBase_wse").glob("*.h")})
    return result
def verify(fold,deep=False):
    w1.verify(fold)
    p=json.loads((OUT/fold/"protocol.json").read_text())
    assert p["status"]=="complete" and p["policy"]==POLICY
    assert p["parent_sha256"]==file_hash(w1.OUT/fold/"protocol.json")
    assert p["manifest_sha256"]==file_hash(ds.fold_dir(fold)/"manifest.jsonl")
    assert p["source_sha256"]==source_hashes(),"Locked W8 source changed"
    assert p["audit_sha256"]==file_hash(OUT/fold/"input_audit.jsonl")
    assert p["labels2d_source_sha256"]==file_hash(ds.V2/"labels2d.jsonl")
    for split in ("train","val"):
        assert p["labels_sha256"][split]==file_hash(OUT/fold/("labels_"+split+".jsonl"))
    if deep:
        for r in read_jsonl(OUT/fold/"input_audit.jsonl"):
            assert file_hash(candidate_path(fold,r["sample_id"]))==r["candidate_sha256"]
            assert file_hash(condition_path(fold,r["sample_id"]))==r["condition_sha256"]
    return p
def condition_path(fold,sid):
    return OUT/fold/"conditions"/(sid.replace("/","__")+".npz")

def setup(fold):
    torch.set_num_threads(2)
    if (OUT/fold/"protocol.json").exists():verify(fold,True);return
    parent=w1.verify(fold);d=OUT/fold;d.mkdir(parents=True,exist_ok=True)
    audit=[];rows=ds.rows_for(fold)
    for i,row in enumerate(rows):
        sid=row["sample_id"];a=w1.scene_input(row,fold)
        pts=points_for(row,fold,0,False)
        supported=w7_inputs.rgb_support(pts,a);old_supported=input_mask(pts,a)
        path=candidate_path(fold,sid);path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists():
            with np.load(path) as z:assert np.array_equal(z["points"],pts)
        else:
            tmp=path.with_suffix(".tmp.npz")
            with tmp.open("wb") as f:np.savez_compressed(f,points=pts)
            tmp.replace(path)
        cond=w7_inputs.condition(row,fold);cp=condition_path(fold,sid);cp.parent.mkdir(parents=True,exist_ok=True)
        if cp.exists():
            with np.load(cp) as z:assert all(np.array_equal(z[k],v) for k,v in cond.items())
        else:
            tmp=cp.with_suffix(".tmp.npz")
            with tmp.open("wb") as f:np.savez_compressed(f,**cond)
            tmp.replace(cp)
        # W1 training was not input-filtered. Stop on unsupported data, never silently discard.
        assert supported.any() and old_supported.any(),f"{sid}: no projection support"
        feature=ss.FEAT/"siglip2"/path.name
        audit.append(dict(sample_id=sid,split=row["split"],scene=row["scene"],
            selected=1200,shortfall=0,usable=True,reason=None,rgb_supported=int(supported.sum()),
            legacy_depth_supported=int(old_supported.sum()),candidate_sha256=file_hash(path),
            condition_sha256=file_hash(cp),cache_sha256=file_hash(row["cache_path"]),
            semantic_sha256=file_hash(feature),theta=12.))
        if i%200==0:print("W8_SETUP",fold,i,len(rows),flush=True)
    jsonl(d/"input_audit.jsonl",audit);jsonl(d/"abstentions.jsonl",[])
    label_audit=prepare_labels(fold,rows)
    counts={split:dict(total=sum(x["split"]==split for x in audit),
        usable=sum(x["split"]==split for x in audit),empty=0,shortfall=0)
        for split in ("train","val","test")}
    atomic_json(d/"protocol.json",dict(status="complete",fold=fold,policy=POLICY,counts=counts,
        parent_sha256=file_hash(w1.OUT/fold/"protocol.json"),manifest_sha256=parent["manifest_sha256"],
        source_sha256=source_hashes(),audit_sha256=file_hash(d/"input_audit.jsonl"),
        GT_in_sampler=False,label_audit=label_audit,
        labels_sha256={split:file_hash(d/("labels_"+split+".jsonl")) for split in ("train","val")},
        labels2d_source_sha256=file_hash(ds.V2/"labels2d.jsonl"),
        exact_W1_candidate_recipe=True,no_depth_in_scorer=True,depth_in_supervision_only=True))
    print("W8_SETUP_COMPLETE",fold,json.dumps(counts),flush=True)

def prepare_labels(fold,rows):
    labels=ds.train_labels();audit={}
    for split in ("train","val"):
        records=[dict(sample_id=r["sample_id"],split=split,
            **{k:labels[r["sample_id"]][k] for k in ("uv","location_valid","inout","inout_valid")})
            for r in rows if r["split"]==split]
        jsonl(OUT/fold/("labels_"+split+".jsonl"),records)
        audit[split]=dict(total=len(records),valid2d=sum(any(x["location_valid"]) for x in records))
    return audit

def points_for(row,fold,epoch=0,jitter=False):
    return w1.queries(w1.scene_input(row,fold),row["sample_id"],"surface_mixed",epoch,42,jitter)[0]

def supervision_labels(fold,rows):
    splits={r["split"] for r in rows}
    assert splits and splits <= {"train","val"},"Test GT must never enter training loader"
    allowed={r["sample_id"] for r in rows}
    labels={}
    for split in splits:
        for x in read_jsonl(OUT/fold/("labels_"+split+".jsonl")):
            if x["sample_id"] in allowed:labels[x["sample_id"]]=x
    assert set(labels)==allowed
    return labels

@lru_cache(maxsize=4)
def audit_table(fold):
    return {r["sample_id"]:r for r in read_jsonl(OUT/fold/"input_audit.jsonl")}
@lru_cache(maxsize=128)
def candidate(fold,sid):
    with np.load(candidate_path(fold,sid)) as z:return z["points"].copy()
@lru_cache(maxsize=128)
def conditioning(fold,sid):
    with np.load(condition_path(fold,sid)) as z:return {k:z[k].copy() for k in z.files}

def build_model():
    args=dict(semantic_dim=1152,dimension=128,heads=4,gate_gamma=10.)
    seed_everything(SEED)
    return PersonViewScorer(**args),args,f"fresh W7 init seed {SEED}"

class Dataset(ds.Dataset):
    def __init__(self,rows,fold,labels=None):
        super().__init__(rows,"W8",labels);self.fold=fold
        if labels is not None:
            assert all(r["split"] in ("train","val") for r in rows)
            assert all(labels[r["sample_id"]]["split"]==r["split"] for r in rows)
    def batch(self,indices,device):
        chosen=[self.rows[int(i)] for i in indices];inputs=[];aux=[]
        assert chosen
        for row in chosen:
            sid=row["sample_id"];assert audit_table(self.fold)[sid]["usable"]
            a=ds.arrays(row["cache_path"])
            x={k:a[k].copy() for k in ("K","RT","image_hw","scene_scale_m")}
            x.update(conditioning(self.fold,sid))
            x["semantic"]=ss.store("siglip2",sid)["semantic"]
            x["query_xyz_m"]=points_for(row,self.fold,self.epoch,self.jitter)
            x["query_mask"]=np.ones(1200,bool)
            inputs.append(x)
            if self.labels is not None:
                aux.append({k:a[k].copy() for k in ("depth_m","depth_valid")})
        tensors={k:torch.from_numpy(np.stack([x[k] for x in inputs])).to(device) for k in inputs[0]}
        gt=None
        if self.labels is not None:
            lab=[ds.label_arrays(self.labels[r["sample_id"]]) for r in chosen]
            gt={k:torch.from_numpy(np.stack([x[k] for x in lab])).to(device) for k in lab[0]}
            geometry_cache=dict(tensors,**{k:torch.from_numpy(np.stack([x[k] for x in aux])).to(device) for k in aux[0]})
            gt.update(legacy_geometry(geometry_cache))
        assert not {"depth_m","depth_valid","delta","target_xyz"}&set(tensors)
        return tensors,gt,[r["sample_id"] for r in chosen]
def usable_indices(rows,fold):
    t=audit_table(fold)
    return np.asarray([i for i,r in enumerate(rows) if t[r["sample_id"]]["usable"]],dtype=np.int64)
def smoke(fold):
    verify(fold,True);cfg=ds.configuration(fold);table=audit_table(fold)
    train_rows=[r for r in ds.rows_for(fold) if r["split"]=="train"]
    labels=supervision_labels(fold,train_rows)
    tr=[r for r in train_rows if table[r["sample_id"]]["usable"] and any(labels[r["sample_id"]]["location_valid"])]
    chosen=[min((r for r in tr if r["scene"]==s),key=lambda r:table[r["sample_id"]]["selected"])
        for s in FOLDS if s!=fold]
    # Ensure the smoke contains a full budget case as well as short real cases.
    chosen.append(max(tr,key=lambda r:table[r["sample_id"]]["selected"]))
    model,args,src=build_model();initial=state_hash(model)
    replica,args2,_=build_model()
    assert state_hash(replica)==initial and args2==args
    del replica
    model=model.cuda();data=Dataset(chosen,fold,{r["sample_id"]:labels[r["sample_id"]] for r in chosen})
    fixed,gt,ids=data.batch(range(len(chosen)),"cuda")
    reference=w1.Dataset(chosen,fold)
    old,_,_=reference.batch(range(len(chosen)),"cuda")
    assert torch.equal(fixed["query_xyz_m"],old["query_xyz_m"])
    data.set_epoch(1,True);reference.set_epoch(1,True)
    new,_,_=data.batch(range(len(chosen)),"cuda")
    old_jitter,_,_=reference.batch(range(len(chosen)),"cuda")
    assert torch.equal(new["query_xyz_m"],old_jitter["query_xyz_m"])
    assert not torch.equal(new["query_xyz_m"],fixed["query_xyz_m"])
    data.set_epoch(0,False)
    del reference,old,new,old_jitter
    before_pred=model(fixed);before=float(distribution_loss(before_pred,gt,fixed,**loss_parameters(cfg))[0].detach())
    # No pad mass, and batched short sample agrees with independently evaluated sample.
    assert (before_pred["probabilities"][~fixed["query_mask"]]==0).all()
    one,_,_=data.batch([0],"cuda")
    with torch.no_grad():
        o=model(one)
        torch.testing.assert_close(o["gaze_xyz_m"][0],before_pred["gaze_xyz_m"][0],rtol=1e-4,atol=1e-4)
    del before_pred
    opt=torch.optim.Adam(model.parameters(),lr=cfg["optimizer"]["learning_rate"])
    for _ in range(12):
        opt.zero_grad();loss,_=distribution_loss(model(fixed),gt,fixed,**loss_parameters(cfg))
        assert torch.isfinite(loss);loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        opt.step()
    with torch.no_grad():
        pred=model(fixed);after=float(distribution_loss(pred,gt,fixed,**loss_parameters(cfg))[0])
        assert after<before
        torch.testing.assert_close(pred["probabilities"].sum(-1),torch.ones(len(chosen),device="cuda"))
        for m in METHODS:
            dec=decode_prediction(pred,fixed,m,gamma=model.gate_gamma)
            assert torch.isfinite(dec["gaze_xyz_m"]).all() and torch.isfinite(dec["inout_probability"]).all()
    atomic_json(run_dir(fold)/"smoke.json",dict(status="passed",samples=ids,before=before,after=after,
        counts=fixed["query_mask"].sum(-1).tolist(),padding_zero_probability=True,
        batch_vs_single=True,initial_state_sha256=initial,train_candidates_fixed=False,train_jitter=True))
    del model,opt;torch.cuda.empty_cache()
    print("W8_SMOKE",fold,before,after,flush=True)
def train(fold):
    p=verify(fold);d=run_dir(fold);d.mkdir(parents=True,exist_ok=True)
    if (d/"run.json").exists() and json.loads((d/"run.json").read_text())["status"]=="complete":return
    assert json.loads((d/"smoke.json").read_text())["status"]=="passed"
    cfg=ds.configuration(fold);rows=ds.rows_for(fold)
    tr=[r for r in rows if r["split"]=="train"];va=[r for r in rows if r["split"]=="val"]
    td,vd=Dataset(tr,fold,supervision_labels(fold,tr)),Dataset(va,fold,supervision_labels(fold,va))
    ti,vi=usable_indices(tr,fold),usable_indices(va,fold)
    model,args,src=build_model();ih=state_hash(model);seed_everything(SEED);model=model.cuda()
    opt=torch.optim.Adam(model.parameters(),lr=cfg["optimizer"]["learning_rate"])
    ph=file_hash(OUT/fold/"protocol.json")
    atomic_json(d/"config.json",dict(**POLICY,seed=SEED,fold=fold,optimizer=cfg["optimizer"],loss_parameters=loss_parameters(cfg),
        model_arguments=args,initial_state_sha256=ih,init=src,protocol_sha256=ph,
        manifest_sha256=p["manifest_sha256"],counts=p["counts"],label_audit=p["label_audit"]))
    best=float("inf");bad=0;history=[];first=1;start=time.time()
    if (d/"last.pt").exists():
        c=torch.load(d/"last.pt",map_location="cpu",weights_only=False)
        assert c["protocol_sha256"]==ph and c["initial_state_sha256"]==ih
        model.load_state_dict(c["state_dict"]);opt.load_state_dict(c["optimizer"])
        best,bad,history,first=c["best"],c["bad"],c["history"],c["epoch"]+1
        if "rng_cpu" in c:
            torch.set_rng_state(c["rng_cpu"]);torch.cuda.set_rng_state_all(c["rng_cuda"])
    for epoch in range(first,cfg["optimizer"]["epochs"]+1):
        if bad>=cfg["optimizer"]["patience"]:break
        full_order=np.random.default_rng(SEED+epoch).permutation(len(tr))
        usable=set(ti.tolist());order=np.array([j for j in full_order if j in usable])
        td.set_epoch(epoch,True);vd.set_epoch(0,False)
        trainmetrics=run_epoch(model,td,order,"cuda",cfg,opt)
        with torch.no_grad():valmetrics=run_epoch(model,vd,vi,"cuda",cfg)
        assert trainmetrics["samples"]==len(ti) and valmetrics["samples"]==len(vi)
        for metrics,total,active in [(trainmetrics,len(tr),len(ti)),(valmetrics,len(va),len(vi))]:
            metrics.update(input_samples=total,input_abstentions=total-active)
        entry=dict(epoch=epoch,train=trainmetrics,val=valmetrics,seconds=time.time()-start,
            full_order_sha256=hashlib.sha256("\n".join(tr[i]["sample_id"] for i in full_order).encode()).hexdigest())
        history.append(entry);print("W8_EPOCH",fold,json.dumps(entry),flush=True)
        info=dict(state_dict=model.state_dict(),model_arguments=args,fold=fold,variant="W8",seed=SEED,
            epoch=epoch,val_loss=valmetrics["loss"],initial_state_sha256=ih,protocol_sha256=ph,
            manifest_sha256=p["manifest_sha256"],init=src)
        if valmetrics["loss"]<best:
            best,bad=valmetrics["loss"],0
            torch.save(info,d/"best.pt.tmp");(d/"best.pt.tmp").replace(d/"best.pt")
        else:bad+=1
        torch.save(dict(info,optimizer=opt.state_dict(),best=best,bad=bad,history=history,
            rng_cpu=torch.get_rng_state(),rng_cuda=torch.cuda.get_rng_state_all()),d/"last.pt.tmp")
        (d/"last.pt.tmp").replace(d/"last.pt");atomic_json(d/"history.json",history)
        atomic_json(d/"run.json",dict(status="training",fold=fold,epoch=epoch,best_validation_loss=best,
            counts=p["counts"],initial_state_sha256=ih,protocol_sha256=ph))
    assert history
    status=json.loads((d/"run.json").read_text());status["status"]="complete";atomic_json(d/"run.json",status)
    del model,opt;torch.cuda.empty_cache()
def evaluate(fold):
    verify(fold);d=run_dir(fold);out=d/"evaluation";out.mkdir(parents=True,exist_ok=True)
    assert json.loads((d/"run.json").read_text())["status"]=="complete"
    c=torch.load(d/"best.pt",map_location="cpu",weights_only=True)
    assert c["protocol_sha256"]==file_hash(OUT/fold/"protocol.json")
    model,_,_=build_model();assert state_hash(model)==c["initial_state_sha256"]
    model.load_state_dict(c["state_dict"]);model=model.cuda().eval()
    rows=[r for r in ds.rows_for(fold) if r["split"]=="test"]
    active=usable_indices(rows,fold);data=Dataset(rows,fold)
    gt2=ds.train_labels();gt3={r["sample_id"]:r for r in read_jsonl(ds.V2/"evaluation_only.jsonl")}
    predictions={m:{} for m in METHODS};probdir=out/"probabilities";probdir.mkdir(exist_ok=True)
    with torch.no_grad():
        for off in range(0,len(active),8):
            idx=active[off:off+8];inp,_,_=data.batch(idx,"cuda");res=model(inp)
            torch.testing.assert_close(res["probabilities"].sum(-1),torch.ones(len(idx),device="cuda"))
            assert (res["probabilities"][~inp["query_mask"]]==0).all()
            decoded={m:decode_prediction(res,inp,m,gamma=model.gate_gamma) for m in METHODS}
            for b,j in enumerate(idx):
                row=rows[j];sid=row["sample_id"];lab=gt3.get(sid,{})
                target=ds.valid_point(lab.get("target_3d",{}));eye=ds.valid_point(lab.get("eye_3d",{}))
                n=int(inp["query_mask"][b].sum());points=inp["query_xyz_m"][b,:n].cpu().numpy()
                probs=res["probabilities"][b,:n].cpu().numpy()
                path=probdir/(sid.replace("/","__")+".npz")
                with path.with_suffix(".tmp.npz").open("wb") as f:
                    np.savez_compressed(f,points=points,probabilities=probs,valid=res["valid"][b,:,:n].cpu().numpy(),
                        view_attention=res["view_attention"][b,:,:n].cpu().numpy(),
                        head_attention=res["head_attention"][b].cpu().numpy())
                path.with_suffix(".tmp.npz").replace(path)
                for m,dec in decoded.items():
                    xyz=dec["gaze_xyz_m"][b].cpu().numpy();uv=dec["reprojected_uv"][b].cpu().numpy()
                    prob=dec["inout_probability"][b].cpu().numpy();z=dec["camera_z"][b].cpu().numpy()
                    assert np.isfinite(xyz).all() and np.isfinite(uv).all() and np.isfinite(prob).all()
                    views=[];l=gt2[sid]
                    for k,v in enumerate(row["views"]):
                        views.append(dict(camera=v["camera"],predicted_uv=uv[k].tolist(),predicted_camera_z=float(z[k]),
                            predicted_in_front=bool(z[k]>0),distance_2d=float(np.linalg.norm(uv[k]-np.asarray(l["uv"][k])))
                                if l["location_valid"][k] else None,
                            inout_valid=bool(l["inout_valid"][k]),inout_gt=l["inout"][k],inout_probability=float(prob[k]),
                            head_visible=v["head_bbox_xyxy"] is not None))
                    predictions[m][sid]=dict(sample_id=sid,status="predicted",candidate_count=n,gaze_xyz=xyz.tolist(),
                        distance_3d=float(np.linalg.norm(xyz-target)) if target is not None else None,
                        angle_degrees=ds.angle_deg(xyz-eye,target-eye) if target is not None and eye is not None else None,
                        radial_error=float(np.linalg.norm(xyz-eye)-np.linalg.norm(target-eye)) if target is not None and eye is not None else None,
                        views=views)
    reference_w6=(parent6.run_dir(fold) if SEED==42 else
        ROOT/"outputs/W6_gt3d_unbounded_surface_seed43_v1"/fold/"seed43/W6")
    refs={
        "S2":read_jsonl(ss.OUT/fold/"seed42/evaluation/predictions_A3_siglip2.jsonl"),
        "W1":read_jsonl(w2.w1.OUT/fold/"evaluation/predictions_W1.jsonl"),
        "W2":read_jsonl(w2.OUT/fold/"evaluation/predictions_W2.jsonl"),
        "W5":read_jsonl(w5.run_dir(fold)/"evaluation/predictions_global_mean.jsonl"),
        "W6_same_seed":read_jsonl(reference_w6/"evaluation/predictions_global_mean.jsonl")}
    ids=[r["sample_id"] for r in rows]
    assert all([x["sample_id"] for x in v]==ids for v in refs.values())
    active_ids={rows[j]["sample_id"] for j in active}
    failures=[dict(sample_id=r["sample_id"],status="abstained",reason=audit_table(fold)[r["sample_id"]]["reason"],
        has_3d_gt=ds.valid_point(gt3.get(r["sample_id"],{}).get("target_3d",{})) is not None,
        valid_2d_views=sum(gt2[r["sample_id"]]["location_valid"]),valid_inout_views=sum(gt2[r["sample_id"]]["inout_valid"]),
        gaze_xyz=None,views=[]) for r in rows if r["sample_id"] not in active_ids]
    failmap={r["sample_id"]:r for r in failures}
    validpred={m:[predictions[m][sid] for sid in ids if sid in active_ids] for m in METHODS}
    for m in METHODS:
        jsonl(out/("predictions_"+m+".jsonl"),[predictions[m].get(sid,failmap.get(sid)) for sid in ids])
    jsonl(out/"abstentions.jsonl",failures)
    # All displayed pairwise comparisons use exactly the same successful IDs.
    paired_ids=active_ids.intersection(*(set(r["sample_id"] for r in v if r.get("gaze_xyz") is not None) for v in refs.values()))
    commonrefs={k:[r for r in v if r["sample_id"] in paired_ids] for k,v in refs.items()}
    pairedpred={m:[r for r in v if r["sample_id"] in paired_ids] for m,v in validpred.items()}
    metrics={m:metrics_for(v,"cm") for m,v in validpred.items()}
    paired={b:{m:ds.paired(commonrefs[b],v,"distance_3d") for m,v in pairedpred.items()} for b in refs}
    atomic_json(out/"metrics.json",dict(status="complete",fold=fold,seed=SEED,metrics=metrics,
        test_samples=len(rows),predicted_samples=len(active),input_abstentions=len(failures),unexpected_failures=0,
        all_test_ids_preserved=True,abstentions=failures,
        baseline_full={k:metrics_for(v,"cm") for k,v in refs.items()},
        baseline_common={k:metrics_for(v,"cm") for k,v in commonrefs.items()},
        paired_comparisons=paired,common_success_ids=sorted(paired_ids),
        metrics_common={m:metrics_for(v,"cm") for m,v in pairedpred.items()},
        epoch=c["epoch"],val_loss=c["val_loss"],
        initial_state_sha256=c["initial_state_sha256"],protocol_sha256=c["protocol_sha256"],
        caveat="Means/AP conditional on successful input support; report abstention rate, counts and common baseline alongside. No imputed error for missing predictions."))
    print("W8_EVALUATED",fold,len(active),len(failures),flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument("stage",choices=["setup","smoke","task"])
    p.add_argument("--fold",choices=FOLDS);p.add_argument("--seed",type=int,choices=[42,43],default=42);a=p.parse_args()
    global SEED
    SEED=a.seed
    if not a.fold:p.error("--fold required")
    elif a.stage=="setup":setup(a.fold)
    elif a.stage=="smoke":smoke(a.fold)
    else:smoke(a.fold);train(a.fold);evaluate(a.fold)
if __name__=="__main__":main()
