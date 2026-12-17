"""W4: fixed W3 candidate ratios, W2 loss/init, paired global_mean/argmax output."""
import argparse,hashlib,json,time
import numpy as np
import torch
from . import w3_candidate_study as w3,w3_sampling as sampling,w2_adaptive_cone as w2
from . import direction_swap_experiment as ds,semantic_study as ss
from .training import read_jsonl,atomic_json,file_hash,seed_everything,run_epoch,loss_parameters
from .w_series import jsonl,state_hash
from .model import self_supervised_loss
from .uniform_decode import decode_prediction
from .evaluation import metrics_for

OUT=ds.ROOT/"outputs/W4_sampling_train_s2_v1"
FOLDS=w3.FOLDS
METHODS=("global_mean","argmax")
TASKS=[(fold,variant) for variant in sampling.RATIOS for fold in FOLDS]

def run_dir(fold,variant):return OUT/fold/"seed42"/variant

class Dataset(ds.Dataset):
    def __init__(self,rows,fold,variant,labels=None):
        super().__init__(rows,variant,labels);self.fold=fold

    def batch(self,indices,device):
        chosen=[self.rows[int(i)] for i in indices];inputs=[]
        for row in chosen:
            a=ds.arrays(row["cache_path"]);sid=row["sample_id"]
            x={k:a[k].copy() for k in ("depth_m","depth_valid","K","RT","image_hw","scene_scale_m")}
            x["semantic"]=ss.store("siglip2",sid)["semantic"]
            x["query_xyz_m"]=sampling.candidates(w3.pool(self.fold,sid),sid,self.variant,self.epoch,self.jitter)[0]
            inputs.append(x)
        tensors={k:torch.from_numpy(np.stack([x[k] for x in inputs])).to(device) for k in inputs[0]}
        gt=None
        if self.labels is not None:
            lab=[ds.label_arrays(self.labels[r["sample_id"]]) for r in chosen]
            gt={k:torch.from_numpy(np.stack([x[k] for x in lab])).to(device) for k in lab[0]}
        return tensors,gt,[r["sample_id"] for r in chosen]

def verify(fold):
    p=w3.verify(fold,True)
    assert json.loads((w3.OUT/"summary.json").read_text())["status"]=="complete"
    return p

def smoke(fold,variant):
    verify(fold);cfg=ds.configuration(fold)
    rows=[r for r in ds.rows_for(fold) if r["split"]=="train"]
    chosen=[next(r for r in rows if r["scene"]==s) for s in FOLDS if s!=fold]
    data=Dataset(chosen,fold,variant,ds.train_labels())
    model,args,src=ss.build_model(w2.SPEC,42);initial=state_hash(model)
    reference=torch.load(w2.OUT/fold/"seed42/W2/best.pt",map_location="cpu",weights_only=True)
    assert initial==reference["initial_state_sha256"] and args==reference["model_arguments"]
    model=model.cuda();opt=torch.optim.Adam(model.parameters(),lr=cfg["optimizer"]["learning_rate"])
    fixed,gt,ids=data.batch(range(len(chosen)),"cuda");same,_,_=data.batch(range(len(chosen)),"cuda")
    assert torch.equal(fixed["query_xyz_m"],same["query_xyz_m"])
    data.set_epoch(1,True);shift,_,_=data.batch(range(len(chosen)),"cuda")
    assert not torch.equal(fixed["query_xyz_m"],shift["query_xyz_m"])
    with torch.no_grad():before=float(self_supervised_loss(model(fixed),gt,**loss_parameters(cfg))[0])
    for _ in range(5):
        opt.zero_grad();pred=model(fixed);loss,_=self_supervised_loss(pred,gt,**loss_parameters(cfg))
        if not torch.isfinite(loss):raise RuntimeError("nonfinite smoke loss")
        loss.backward()
        assert all(torch.isfinite(v.grad).all() for v in model.parameters() if v.grad is not None)
        opt.step()
    with torch.no_grad():
        pred=model(fixed);after=float(self_supervised_loss(pred,gt,**loss_parameters(cfg))[0])
        torch.testing.assert_close(pred["probabilities"].sum(-1),torch.ones(len(chosen),device="cuda"))
        for method in METHODS:
            out=decode_prediction(pred,fixed,method,gamma=model.gate_gamma)
            assert torch.isfinite(out["gaze_xyz_m"]).all()
            assert torch.isfinite(out["reprojected_uv"]).all()
            if method=="global_mean":
                torch.testing.assert_close(out["gaze_xyz_m"],pred["gaze_xyz_m"])
                torch.testing.assert_close(out["inout_probability"],pred["inout_probability"])
    assert after<before,"smoke loss did not decrease"
    atomic_json(run_dir(fold,variant)/"smoke.json",dict(status="passed",samples=ids,before=before,after=after,
        initial_state_sha256=initial,deterministic_test=True,train_resampling=True,decode_gate_recomputed=True))
    del model,opt;torch.cuda.empty_cache()
    print("W4_SMOKE",fold,variant,before,after,flush=True)

def train(fold,variant):
    p=verify(fold);d=run_dir(fold,variant);d.mkdir(parents=True,exist_ok=True)
    if (d/"run.json").exists() and json.loads((d/"run.json").read_text())["status"]=="complete":return
    assert json.loads((d/"smoke.json").read_text())["status"]=="passed"
    cfg=ds.configuration(fold);rows=ds.rows_for(fold);labels=ds.train_labels()
    trrows=[r for r in rows if r["split"]=="train"];varows=[r for r in rows if r["split"]=="val"]
    td,vd=Dataset(trrows,fold,variant,labels),Dataset(varows,fold,variant,labels)
    model,args,src=ss.build_model(w2.SPEC,42);initial_hash=state_hash(model)
    seed_everything(42);model=model.cuda();opt=torch.optim.Adam(model.parameters(),lr=cfg["optimizer"]["learning_rate"])
    best=float("inf");bad=0;history=[];first=1;start=time.time()
    protocol_hash=file_hash(w3.OUT/fold/"protocol.json")
    config=dict(experiment="W4",variant=variant,fold=fold,seed=42,optimizer=cfg["optimizer"],
        loss=loss_parameters(cfg),candidate_ratio=sampling.RATIOS[variant],model_arguments=args,
        initial_state_sha256=initial_hash,init=src,manifest_sha256=p["manifest_sha256"],
        protocol_sha256=protocol_hash,decoder_training="global_mean",decoder_evaluation=METHODS,
        candidate_distribution="W3 volume + voxel-balanced Pi3X surface; input-only",
        checkpoint_selection="own fixed-ratio validation KL10+BCE; no test/3D selection",
        density_note="no importance reweighting; density change is part of sampling intervention")
    atomic_json(d/"config.json",config)
    if (d/"last.pt").exists():
        c=torch.load(d/"last.pt",map_location="cpu",weights_only=False)
        assert c["initial_state_sha256"]==initial_hash and c["protocol_sha256"]==protocol_hash
        assert c["variant"]==variant
        model.load_state_dict(c["state_dict"]);opt.load_state_dict(c["optimizer"])
        best,bad,history,first=c["best"],c["bad"],c["history"],c["epoch"]+1
    for epoch in range(first,cfg["optimizer"]["epochs"]+1):
        if bad>=cfg["optimizer"]["patience"]:break
        order=np.random.default_rng(42+epoch).permutation(len(trrows))
        td.set_epoch(epoch,True);vd.set_epoch(0,False)
        tr=run_epoch(model,td,order,"cuda",cfg,opt)
        with torch.no_grad():va=run_epoch(model,vd,np.arange(len(varows)),"cuda",cfg)
        assert np.isfinite(tr["loss"]) and np.isfinite(va["loss"])
        assert tr["samples"]==len(trrows) and va["samples"]==len(varows)
        entry=dict(epoch=epoch,train=tr,val=va,seconds=time.time()-start,
            order_sha256=hashlib.sha256("\n".join(trrows[i]["sample_id"] for i in order).encode()).hexdigest())
        history.append(entry);print("W4_EPOCH",fold,variant,json.dumps(entry),flush=True)
        info=dict(state_dict=model.state_dict(),model_arguments=args,variant=variant,fold=fold,seed=42,
            epoch=epoch,val_loss=va["loss"],init=src,initial_state_sha256=initial_hash,
            manifest_sha256=p["manifest_sha256"],protocol_sha256=protocol_hash)
        if va["loss"]<best:
            best,bad=va["loss"],0;torch.save(info,d/"best.pt.tmp");(d/"best.pt.tmp").replace(d/"best.pt")
        else:bad+=1
        torch.save(dict(info,optimizer=opt.state_dict(),best=best,bad=bad,history=history),d/"last.pt.tmp")
        (d/"last.pt.tmp").replace(d/"last.pt")
        atomic_json(d/"history.json",history)
        atomic_json(d/"run.json",dict(status="training",fold=fold,variant=variant,epoch=epoch,
            best_validation_loss=best,train_samples=len(trrows),val_samples=len(varows),initial_state_sha256=initial_hash))
    if not history:raise RuntimeError("empty training")
    status=json.loads((d/"run.json").read_text());status["status"]="complete";atomic_json(d/"run.json",status)
    del model,opt;torch.cuda.empty_cache()

def evaluate(fold,variant):
    verify(fold);d=run_dir(fold,variant);out=d/"evaluation";out.mkdir(parents=True,exist_ok=True)
    assert json.loads((d/"run.json").read_text())["status"]=="complete"
    c=torch.load(d/"best.pt",map_location="cpu",weights_only=True)
    model,_,_=ss.build_model(w2.SPEC,42);assert state_hash(model)==c["initial_state_sha256"]
    model.load_state_dict(c["state_dict"]);model=model.cuda().eval()
    rows=[r for r in ds.rows_for(fold) if r["split"]=="test"]
    dataset=Dataset(rows,fold,variant)
    gt2=ds.train_labels();gt3={r["sample_id"]:r for r in read_jsonl(ds.V2/"evaluation_only.jsonl")}
    preds={m:[] for m in METHODS};prob_dir=out/"probabilities";prob_dir.mkdir(exist_ok=True)
    with torch.no_grad():
        for off in range(0,len(rows),8):
            idx=list(range(off,min(off+8,len(rows))));inp,_,_=dataset.batch(idx,"cuda");res=model(inp)
            torch.testing.assert_close(res["probabilities"].sum(-1),torch.ones(len(idx),device="cuda"))
            decoded={m:decode_prediction(res,inp,m,gamma=model.gate_gamma) for m in METHODS}
            torch.testing.assert_close(decoded["global_mean"]["inout_probability"],res["inout_probability"])
            for b,j in enumerate(idx):
                row=rows[j];sid=row["sample_id"];lab=gt3.get(sid,{})
                target=ds.valid_point(lab.get("target_3d",{}));eye=ds.valid_point(lab.get("eye_3d",{}))
                points=inp["query_xyz_m"][b].cpu().numpy();p=res["probabilities"][b].cpu().numpy()
                path=prob_dir/(sid.replace("/","__")+".npz")
                with path.with_suffix(".tmp.npz").open("wb") as f:
                    np.savez_compressed(f,points=points,probabilities=p,valid=res["valid"][b].cpu().numpy())
                path.with_suffix(".tmp.npz").replace(path)
                for method in METHODS:
                    decoded_one=decoded[method]
                    xyz=decoded_one["gaze_xyz_m"][b].cpu().numpy()
                    uv=decoded_one["reprojected_uv"][b].cpu().numpy()
                    prob=decoded_one["inout_probability"][b].cpu().numpy()
                    assert np.isfinite(xyz).all() and np.isfinite(uv).all() and np.isfinite(prob).all()
                    views=[];labels=gt2[sid]
                    for k,view in enumerate(row["views"]):
                        ok=bool(labels["location_valid"][k])
                        views.append(dict(camera=view["camera"],predicted_uv=uv[k].tolist(),
                            distance_2d=float(np.linalg.norm(uv[k]-np.asarray(labels["uv"][k]))) if ok else None,
                            inout_valid=bool(labels["inout_valid"][k]),inout_gt=labels["inout"][k],
                            inout_probability=float(prob[k]),head_visible=view["head_bbox_xyxy"] is not None))
                    preds[method].append(dict(sample_id=sid,gaze_xyz=xyz.tolist(),
                        distance_3d=float(np.linalg.norm(xyz-target)) if target is not None else None,
                        angle_degrees=ds.angle_deg(xyz-eye,target-eye) if target is not None and eye is not None else None,
                        radial_error=float(np.linalg.norm(xyz-eye)-np.linalg.norm(target-eye)) if target is not None and eye is not None else None,
                        views=views))
    refs={
        "S2":read_jsonl(ss.OUT/fold/"seed42/evaluation/predictions_A3_siglip2.jsonl"),
        "W1":read_jsonl(w2.w1.OUT/fold/"evaluation/predictions_W1.jsonl"),
        "W2":read_jsonl(w2.OUT/fold/"evaluation/predictions_W2.jsonl")}
    ids=[r["sample_id"] for r in rows]
    assert all([r["sample_id"] for r in v]==ids for v in list(preds.values())+list(refs.values()))
    for method,items in preds.items():jsonl(out/("predictions_"+method+".jsonl"),items)
    paired={m:ds.paired(refs["W2"],preds[m],"distance_3d") for m in METHODS}
    for m in METHODS:paired[m]["note"]="W4 minus W2 global_mean; frame-correlated bootstrap; no multi-seed claim"
    atomic_json(out/"metrics.json",dict(status="complete",fold=fold,variant=variant,seed=42,
        metrics={m:metrics_for(items,"raw_calibration_unit") for m,items in preds.items()},
        baseline_global_mean={m:metrics_for(items,"raw_calibration_unit") for m,items in refs.items()},
        paired_vs_W2=paired,test_samples=len(rows),prediction_failures=0,paired_all_test_samples=True,
        epoch=c["epoch"],val_loss=c["val_loss"],initial_state_sha256=c["initial_state_sha256"],
        caution="global_mean and argmax use identical points/probabilities; inout geometric gate recomputed"))
    print("W4_EVALUATION_COMPLETE",fold,variant,flush=True)

def aggregate():
    reports={v:{f:json.loads((run_dir(f,v)/"evaluation/metrics.json").read_text()) for f in FOLDS}
             for v in sampling.RATIOS}
    keys=("distance_3d","distance_2d_normalized","angle_degrees_using_evaluation_gt_eye","inout_ap")
    def value(m,k):return m[k] if k=="inout_ap" else m[k]["mean"]
    macro={v:{m:{k:float(np.mean([value(reports[v][f]["metrics"][m],k) for f in FOLDS]))
          for k in keys} for m in METHODS} for v in sampling.RATIOS}
    for v in sampling.RATIOS:
        assert sum(reports[v][f]["test_samples"] for f in FOLDS)==2150
        assert all(reports[v][f]["prediction_failures"]==0 and reports[v][f]["paired_all_test_samples"] for f in FOLDS)
    atomic_json(OUT/"summary.json",dict(status="complete",folds=reports,macro=macro,
        seeds=[42],primary="all preregistered ratios reported, no held-out-test selection",
        note="One seed. Baselines use global_mean; changed sampling changes discrete probability support/density."))
    lines=["# W4 空间/表面配比训练与输出对照","",
        "*五种预注册配比各四折训练、评价完成；每折seed42。*","",
        "真实2D GT+原ROI/表面KL10+BCE；SigLIP2、Pi3X、眼点、W2方向与自适应视锥保持不变。",
        "每个模型只训练一次，同时报告global_mean和argmax；两种输出共享候选及概率，并重算几何in/out gate。",
        "表面不足时的空间补位比例见W3审计，不能把名义全表面当成每个样本都全表面。","",
        "| 空间:表面 | 输出 | 3D raw↓ | 2D↓ | 角度↓ | AP↑ |",
        "|---|---|---:|---:|---:|---:|"]
    for v,(ns,nf) in sampling.RATIOS.items():
        for method in METHODS:
            m=macro[v][method];lines.append(f"| {ns}:{nf} | {method} | {m['distance_3d']:.4f} | {m['distance_2d_normalized']:.5f} | {m['angle_degrees_using_evaluation_gt_eye']:.4f} | {m['inout_ap']:.5f} |")
    lines+=["","仅一个种子；全部配比完整报告，不根据测试集挑唯一胜者。保持原loss意味着表面先验仍存在。",
        "三维单位为raw，不声称米；空间采样与表面采样的概率测度不同，本轮没有importance correction。"]
    (OUT/"report.md").write_text("\n".join(lines)+"\n")
    print("W4_COMPLETE",json.dumps(macro),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument("stage",choices=["task","aggregate"])
    p.add_argument("--index",type=int);a=p.parse_args()
    if a.stage=="aggregate":aggregate()
    elif a.index is not None and 0<=a.index<len(TASKS):
        fold,variant=TASKS[a.index];smoke(fold,variant);train(fold,variant);evaluate(fold,variant)
    else:p.error("valid --index required")
if __name__=="__main__":main()
