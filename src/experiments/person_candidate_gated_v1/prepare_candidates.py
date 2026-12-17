"""Generate new R5 candidates from a frozen initial-direction checkpoint.

The sigma fit uses TRAIN labels only. Candidate provenance records the frozen
person checkpoint hash and the exact proposed direction. This script is CPU/GPU
agnostic and never launches Slurm jobs.
"""
import argparse, hashlib, json, math, time
from pathlib import Path
import numpy as np
import torch

from .config import ModelConfig
from .model import PersonCandidateModel
from .workflow import person_sha256
from .adapter import adapt_fixture
from .sampling import fit_ray_sigma, select_r5
from experiments.c0500_ray_v1.common import VARIANTS
from experiments.c0500_ray_v1.data import Dataset
from cvgte.geometry import scene_scale
from experiments.c0500_ray_v1 import gfie

ROOT=Path("/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project")
OUT=ROOT/"outputs/person_candidate_gated_v1"
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def unit(v):
    v=np.asarray(v,float); return v/np.linalg.norm(v)
def load_model(path,device):
    ck=torch.load(path,map_location=device,weights_only=False)
    cfg=ModelConfig(**ck.get("config",{}));m=PersonCandidateModel(cfg).to(device)
    m.load_state_dict(ck["state_dict"]);m.eval()
    return m,sha(path)
def infer_direction(model,ds,indices,dataset,device):
    out=[]
    with torch.inference_mode():
        for start in range(0,len(indices),8):
            ix=indices[start:start+8];x,y,ids=ds.batch(ix,"cpu")
            c=adapt_fixture(x,[ds.rows[int(i)] for i in ix],dataset)
            c={k:(v.to(device) if torch.is_tensor(v) else v) for k,v in c.items()}
            _,d=model.predict_initial(c)
            out.extend(zip(ids,d.cpu().numpy(),c["eye_xyz_cm"].cpu().numpy(),
                           y["target_xyz"].numpy() if y is not None and "target_xyz" in y else np.zeros((len(ix),3))))
    return out
def cloud_for(dataset,row,eye):
    if dataset=="MVGT":
        with np.load(row["cache_path"]) as z:
            if "proposal_cloud" not in z: raise KeyError("MVGT proposal_cloud")
            cloud=z["proposal_cloud"].astype(np.float32)
            RT=z["RT"] if "RT" in z else None
        if RT is None: raise KeyError("MVGT RT")
        scale=float(scene_scale(eye,RT))
    else:
        D=gfie.depth_raster(row)
        vv,uu=np.mgrid[3:gfie.gf.H0:6,3:gfie.gf.W0:6]
        z=D[vv,uu];m=np.isfinite(z)&(z>0)
        cloud=np.stack([(uu[m]+.5-gfie.gf.CX)/gfie.gf.FX*z[m],
                        (vv[m]+.5-gfie.gf.CY)/gfie.gf.FY*z[m],z[m]],-1).astype(np.float32)
        scale=float(np.linalg.norm(eye))
    if not len(cloud): raise ValueError("empty surface cloud")
    r=np.linalg.norm(cloud.astype(float)-eye,axis=1)
    interval=np.array([.03*scale,float(np.percentile(r,95))],np.float32)
    return cloud,interval,scale
def main(args):
    device=torch.device(args.device)
    spec=VARIANTS["R5"];ds=Dataset(args.dataset,args.fold,spec,"train")
    va=Dataset(args.dataset,args.fold,spec,"val");te=Dataset(args.dataset,args.fold,spec,"test",labels=False)
    all_sets=[("train",ds,ds.usable_indices()),("val",va,va.usable_indices()),("test",te,te.usable_indices())]
    if any(not len(ix) for _,_,ix in all_sets): raise RuntimeError("Some R5 input rows are unavailable")
    ck=Path(args.checkpoint);model,cksha=load_model(ck,device)
    person_state_sha256=person_sha256(model)
    train_records=infer_direction(model,ds,ds.usable_indices(),args.dataset,device)
    dirs=[];tgts=[];eyes=[]
    for sid,d,e,t in train_records:
        if np.isfinite(t).all() and np.linalg.norm(t-e)>1e-6:
            dirs.append(d);tgts.append(t);eyes.append(e)
    sigma=fit_ray_sigma(np.asarray(dirs),np.asarray(tgts),np.asarray(eyes),split="train")
    base=OUT/args.dataset/args.fold/"candidates"/f"seed{args.seed}"
    base.mkdir(parents=True,exist_ok=True)
    (base/"ray_sigma.json").write_text(json.dumps(sigma,indent=2)+"\n")
    manifest=[];t0=time.time()
    for split,data,indices in all_sets:
        for start in range(0,len(indices),8):
            ix=indices[start:start+8];x,y,ids=data.batch(ix,"cpu")
            c=adapt_fixture(x,[data.rows[int(i)] for i in ix],args.dataset)
            cdev={k:(v.to(device) if torch.is_tensor(v) else v) for k,v in c.items()}
            with torch.inference_mode():_,pred=model.predict_initial(cdev)
            for j,sid in enumerate(ids):
                row=data.rows[int(ix[j])];eye=c["eye_xyz_cm"][j].numpy();d=pred[j].cpu().numpy()
                cloud,interval,scale=cloud_for(args.dataset,row,eye)
                result=select_r5(cloud,eye,d,interval,scale,sid,sigma_deg=sigma["sigma_deg"],
                                 direction_source_sha256=cksha,budget=400)
                result["provenance"]["person_state_sha256"]=person_state_sha256
                out=base/(sid.replace("/","__")+".npz");np.savez(out,query_xyz_cm=result["query_xyz_cm"],
                    query_mask=result["query_mask"],proposal_direction_world=result["proposal_direction_world"])
                manifest.append(dict(sample_id=sid,split=split,path=str(out),n=int(len(result["query_xyz_cm"])),
                    proposal_direction_world=result["proposal_direction_world"].tolist(),provenance=result["provenance"]))
        print(json.dumps(dict(split=split,done=len([m for m in manifest if m["split"]==split]))),flush=True)
    rec=dict(status="complete",dataset=args.dataset,fold=args.fold,seed=args.seed,checkpoint=str(ck),checkpoint_sha256=cksha,
             sigma=sigma,manifest=manifest,seconds=time.time()-t0,sampler="R5",coordinate_unit="cm",
             coordinate_axes="dataset")
    (base/"manifest.json").write_text(json.dumps(rec,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(rec,ensure_ascii=False,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--dataset",required=True,choices=["MVGT","GFIE"])
    p.add_argument("--fold",required=True);p.add_argument("--checkpoint",required=True)
    p.add_argument("--seed",type=int,default=42);p.add_argument("--device",default="cuda")
    main(p.parse_args())
