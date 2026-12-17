"""Train the gated candidate model on a frozen-person R5 candidate manifest."""
import argparse, json, time, random
from pathlib import Path
import numpy as np
import torch
from .config import ModelConfig, LossConfig
from .model import PersonCandidateModel
from .adapter import adapt_fixture, adapt_labels
from .workflow import validate_prepared_batch
from .loss import joint_loss,angular_degrees,LossMeter
from experiments.c0500_ray_v1.common import VARIANTS
from experiments.c0500_ray_v1.data import Dataset
ROOT=Path("/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project")
OUT=ROOT/"outputs/person_candidate_gated_v1"
def batch(ds,indices,dataset,manifest,device):
    ix=np.asarray(indices,dtype=np.int64);x,y,ids=ds.batch(ix,"cpu")
    c=adapt_fixture(x,[ds.rows[int(i)] for i in ix],dataset);qs=[];receipts=[]
    for sid in ids:
        r=manifest[sid];z=np.load(r["path"])
        qs.append((z["query_xyz_cm"],z["query_mask"],z["proposal_direction_world"]));receipts.append(r["provenance"])
    n=max(len(q[0]) for q in qs)
    c["query_xyz_cm"]=torch.as_tensor(np.stack([np.pad(q[0],((0,n-len(q[0])),(0,0))) for q in qs]),device=device)
    c["query_mask"]=torch.as_tensor(np.stack([np.pad(q[1],(0,n-len(q[1])),constant_values=False) for q in qs]),device=device)
    c["proposal_direction_world"]=torch.as_tensor(np.stack([q[2] for q in qs]),device=device)
    c={k:(v.to(device) if torch.is_tensor(v) else v) for k,v in c.items()}
    y=adapt_labels(y);y={k:(v.to(device) if torch.is_tensor(v) else v) for k,v in y.items()}
    return c,y,receipts,ids
def valid_indices(ds,manifest):
    return np.asarray([i for i,row in enumerate(ds.rows)
        if row["sample_id"] in manifest and manifest[row["sample_id"]]["provenance"].get("status")=="ready"],dtype=np.int64)
@torch.no_grad()
def evaluate(model,ds,indices,dataset,manifest,device,loss_cfg):
    model.eval();distances=[];angles=[];meter=LossMeter()
    for start in range(0,len(indices),8):
        c,y,receipts,_=batch(ds,indices[start:start+8],dataset,manifest,device)
        for r in receipts:validate_prepared_batch(model,c,r)
        out=model(c);value,detail=joint_loss(out,y,c,loss_cfg)
        meter.add(detail)
        good=y["target_valid"].bool() & torch.isfinite(y["target_xyz_cm"]).all(-1) & out["point_direction_valid"]
        if good.any():
            distances.extend(torch.linalg.vector_norm(out["gaze_xyz_cm"]-y["target_xyz_cm"],dim=-1)[good].cpu().tolist())
            gt=torch.nn.functional.normalize(y["target_xyz_cm"]-c["eye_xyz_cm"],dim=-1)
            angles.extend(angular_degrees(out["point_direction"],gt)[good].cpu().tolist())
    return dict(loss=meter.result()["total"],loss_detail=meter.result(),
                distance_3d_cm=float(np.mean(distances)) if distances else None,
                angle_deg=float(np.mean(angles)) if angles else None,samples=len(distances))
def main(args):
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    device=torch.device(args.device);spec=VARIANTS["R5"]
    ds=Dataset(args.dataset,args.fold,spec,"train");va=Dataset(args.dataset,args.fold,spec,"val")
    payload=json.loads(Path(args.manifest).read_text());records={r["sample_id"]:r for r in payload["manifest"]}
    ti=valid_indices(ds,records);vi=valid_indices(va,records)
    if not len(ti) or not len(vi):raise RuntimeError("No ready R5 candidates in train/val manifest")
    init_ck=torch.load(args.initial_checkpoint,map_location=device,weights_only=False)
    cfg=ModelConfig(**init_ck.get("config",{}));model=PersonCandidateModel(cfg).to(device)
    model.load_state_dict(init_ck["state_dict"]);model.freeze_initial()
    opt=torch.optim.Adam([p for p in model.parameters() if p.requires_grad],lr=args.lr);loss_cfg=LossConfig()
    out=OUT/args.dataset/args.fold/"refine"/f"seed{args.seed}";out.mkdir(parents=True,exist_ok=True)
    hist=[];best_angle=float("inf");bestl=float("inf");bad=0;t0=time.time()
    for ep in range(1,args.epochs+1):
        order=np.random.default_rng(args.seed+ep).permutation(ti);train_meter=LossMeter();model.train()
        for s in range(0,len(order),8):
            c,y,receipts,_=batch(ds,order[s:s+8],args.dataset,records,device)
            for r in receipts:validate_prepared_batch(model,c,r)
            opt.zero_grad(set_to_none=True);out_pred=model(c);value,detail=joint_loss(out_pred,y,c,loss_cfg)
            if not torch.isfinite(value):raise RuntimeError("Nonfinite refinement loss")
            if detail["supervised_samples"]:
                value.backward();torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],5.,error_if_nonfinite=True);opt.step()
            train_meter.add(detail)
        val=evaluate(model,va,vi,args.dataset,records,device,loss_cfg)
        row=dict(epoch=ep,train_loss=train_meter.result()["total"],train_loss_detail=train_meter.result(),val=val,seconds=time.time()-t0)
        hist.append(row);print(json.dumps(row),flush=True)
        improved=False
        if val["angle_deg"] is not None and val["angle_deg"]<best_angle:
            best_angle=val["angle_deg"];improved=True
            torch.save(dict(state_dict=model.state_dict(),config=cfg.to_dict(),loss_config=vars(loss_cfg),angle_loss_unit="radian",epoch=ep,selection="best_angle"),out/"best_angle.pt")
        if val["loss"] is not None and val["loss"]<bestl:
            bestl=val["loss"];improved=True;torch.save(dict(state_dict=model.state_dict(),config=cfg.to_dict(),loss_config=vars(loss_cfg),angle_loss_unit="radian",epoch=ep,selection="best_loss"),out/"best_loss.pt")
        (out/"history.json").write_text(json.dumps(hist,ensure_ascii=False,indent=2)+chr(10))
        bad=0 if improved else bad+1
        if bad>=args.patience:break
    record=dict(status="complete",dataset=args.dataset,fold=args.fold,seed=args.seed,initial_checkpoint=args.initial_checkpoint,
        manifest=args.manifest,train_ready=int(len(ti)),val_ready=int(len(vi)),best_angle=best_angle,best_loss=bestl,epochs=len(hist),
        seconds=time.time()-t0,sampler="R5",selection_metrics="validation final point angle and full joint loss")
    (out/"result.json").write_text(json.dumps(record,ensure_ascii=False,indent=2)+chr(10))
    print(json.dumps(record,ensure_ascii=False,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--dataset",choices=["MVGT","GFIE"],required=True);p.add_argument("--fold",required=True)
    p.add_argument("--initial-checkpoint",required=True);p.add_argument("--manifest",required=True);p.add_argument("--seed",type=int,default=42)
    p.add_argument("--device",default="cuda");p.add_argument("--epochs",type=int,default=60);p.add_argument("--patience",type=int,default=10);p.add_argument("--lr",type=float,default=1e-4)
    main(p.parse_args())
