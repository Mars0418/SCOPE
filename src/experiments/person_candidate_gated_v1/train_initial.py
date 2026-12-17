"""Train only the person encoder and initial direction, before R5 candidate generation.

This intentionally reuses the audited C0500 batch adapter for input assembly. It
does not read candidate coordinates in the forward pass. It never submits jobs.
"""
import argparse, json, random, time
from pathlib import Path
import numpy as np
import torch

from .config import ModelConfig
from .model import PersonCandidateModel
from .adapter import adapt_fixture, adapt_labels
from .workflow import direction_step
from .loss import angular_degrees
from experiments.c0500_ray_v1.common import VARIANTS
from experiments.c0500_ray_v1.data import Dataset

ROOT = Path("/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project")
OUT = ROOT / "outputs/person_candidate_gated_v1"

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def make_batch(ds, indices, dataset, device):
    x, y, ids = ds.batch(np.asarray(indices, dtype=np.int64), device)
    rows = [ds.rows[int(i)] for i in indices]
    c = adapt_fixture(x, rows, dataset)
    return c, adapt_labels(y), ids

@torch.no_grad()
def evaluate(model, ds, indices, dataset, device):
    model.eval(); values=[]; count=0
    for start in range(0, len(indices), 8):
        c, y, _ = make_batch(ds, indices[start:start+8], dataset, device)
        _, d = model.predict_initial(c)
        gt = torch.nn.functional.normalize(y["target_xyz_cm"]-c["eye_xyz_cm"], dim=-1)
        good = y["target_valid"].bool() & torch.isfinite(gt).all(-1) & (torch.linalg.vector_norm(y["target_xyz_cm"]-c["eye_xyz_cm"],dim=-1)>1e-6)
        if good.any():
            err = angular_degrees(d[good],gt[good])
            values.extend(err.cpu().tolist()); count += int(good.sum())
    return dict(mean_deg=float(np.mean(values)) if values else None,
                median_deg=float(np.median(values)) if values else None,
                samples=count)

def save(path, model, config, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state_dict=model.state_dict(), config=config, record=record), path)

def main(args):
    if args.dataset == "GFIE" and args.fold != "official":
        raise ValueError("GFIE must use fold=official")
    seed_all(args.seed)
    device = torch.device(args.device)
    spec = VARIANTS["R5"]
    tr = Dataset(args.dataset, args.fold, spec, "train")
    va = Dataset(args.dataset, args.fold, spec, "val")
    ti, vi = tr.usable_indices(), va.usable_indices()
    if not len(ti) or not len(vi):
        raise RuntimeError(f"R5 input caches unavailable: train={len(ti)} val={len(vi)}")
    cfg = ModelConfig(max_views=6)
    model = PersonCandidateModel(cfg).to(device)
    opt = torch.optim.Adam(model.person.parameters(), lr=args.lr)
    out = OUT / args.dataset / args.fold / "initial" / f"seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    best = None; bad = 0; history=[]; start_time=time.time()
    for epoch in range(1, args.epochs+1):
        model.train()
        order = np.random.default_rng(args.seed+epoch).permutation(ti)
        train_losses=[]; train_n=0
        for start in range(0, len(order), 8):
            c,y,_ = make_batch(tr, order[start:start+8], args.dataset, device)
            result=direction_step(model,c,y,opt)
            train_losses.append(result["loss"]*result["supervised_samples"]); train_n += result["supervised_samples"]
        val=evaluate(model,va,vi,args.dataset,device)
        row=dict(epoch=epoch,train_loss=float(sum(train_losses)/train_n) if train_n else None,
                 train_samples=train_n,val=val,seconds=time.time()-start_time)
        history.append(row); print(json.dumps(row), flush=True)
        score=val["mean_deg"] if val["mean_deg"] is not None else float("inf")
        if best is None or score < best["score"]:
            best=dict(score=score,epoch=epoch)
            save(out/"best_initial.pt",model,cfg.to_dict(),best); bad=0
        else: bad += 1
        save(out/"last_initial.pt",model,cfg.to_dict(),dict(epoch=epoch,history=history))
        (out/"history.json").write_text(json.dumps(history,ensure_ascii=False,indent=2)+"\n")
        if bad >= args.patience: break
    record=dict(status="complete",dataset=args.dataset,fold=args.fold,seed=args.seed,
                train_rows=len(tr.rows),train_usable=int(len(ti)),val_rows=len(va.rows),val_usable=int(len(vi)),
                best=best,history=history,device=str(device),candidate_protocol="R5",
                note="Initial encoder only; candidate coordinates are not read by model.predict_initial")
    (out/"result.json").write_text(json.dumps(record,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(record,ensure_ascii=False,indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--dataset",choices=["MVGT","GFIE"],required=True)
    p.add_argument("--fold",required=True);p.add_argument("--seed",type=int,default=42)
    p.add_argument("--device",default="cuda");p.add_argument("--epochs",type=int,default=30)
    p.add_argument("--patience",type=int,default=5);p.add_argument("--lr",type=float,default=3e-4)
    main(p.parse_args())
