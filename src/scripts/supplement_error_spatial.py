"""Supplement existing frozen S2 diagnostic with physical probability-cloud distances."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from cvgte import error_decomposition_v1 as ed
from cvgte.model import RayMarchingDecoder
from cvgte.training import read_jsonl,atomic_json,file_hash,seed_everything

@torch.inference_mode()
def main(fold):
    seed_everything(42)
    out=ed.OUT/fold
    original={r["sample_id"]:r for r in read_jsonl(out/"records.jsonl")}
    rows=[r for r in ed.ds.rows_for(fold) if r["split"] in ("val","test")]
    checkpoint=ed.checkpoint(fold,"S2_siglip512")
    c=torch.load(checkpoint,map_location="cpu",weights_only=True)
    model=RayMarchingDecoder(**c["model_arguments"]).cuda().eval()
    model.load_state_dict(c["state_dict"])
    data=ed.ss.Dataset(rows,None,42,ed.ss.VARIANTS["A3_siglip2"])
    gt3={x["sample_id"]:x for x in read_jsonl(ed.ds.V2/"evaluation_only.jsonl")}
    results=[];maxerr=0.
    path=out/"S2_spatial.jsonl";tmp=path.with_suffix(".jsonl.tmp")
    with open(tmp,"w") as stream:
        for off in range(0,len(rows),4):
            indices=list(range(off,min(off+4,len(rows))))
            inp,_,ids=data.batch(indices,"cuda");pred=model(inp)
            for j,idx in enumerate(indices):
                sid=ids[j];old=original[sid]
                rec=dict(sample_id=sid,split=rows[idx]["split"],fold=fold,
                         target_gt_valid=old["target_gt_valid"])
                if old["target_gt_valid"]:
                    xyz=pred["gaze_xyz_m"][j].cpu().numpy().astype(float)
                    err=float(np.max(np.abs(xyz-old["prediction"]["S2_siglip512"]["mean_xyz"])))
                    maxerr=max(maxerr,err);assert err<.005,(sid,err)
                    pts=inp["query_xyz_m"][j].cpu().numpy().astype(float)
                    p=pred["probabilities"][j].cpu().numpy().astype(float)
                    p=p/p.sum()
                    usable=pred["valid"][j].any(0).cpu().numpy()
                    peak=int(p.argmax())
                    ranked=np.argsort(np.where(usable,p,-np.inf))[::-1]
                    top=ranked[:min(10,int(usable.sum()))]
                    gt=ed.ds.valid_point(gt3[sid]["target_3d"])
                    dist=np.linalg.norm(pts-gt,axis=-1)
                    scale=old["scene_scale"]
                    near={str(t):(dist<=t*scale)&usable for t in ed.RADII}
                    weights=p[top]/p[top].sum()
                    topmean=(weights[:,None]*pts[top]).sum(0)
                    rec.update(usable_candidates=int(usable.sum()),
                        mean_to_argmax=float(np.linalg.norm(xyz-pts[peak])),
                        mean_to_nearest_top10=float(np.linalg.norm(pts[top]-xyz,axis=-1).min()),
                        probability_cloud_rms=float(np.sqrt((p*np.square(pts-xyz).sum(-1)).sum())),
                        top10_probability=float(p[top].sum()),
                        top10_weighted_mean_error=float(np.linalg.norm(topmean-gt)),
                        uniform_near_mass={t:float(m.sum()/usable.sum()) for t,m in near.items()})
                stream.write(json.dumps(rec,allow_nan=False)+"\n");results.append(rec)
            if off%200==0:print(fold,len(results),len(rows),flush=True)
    tmp.replace(path)
    atomic_json(out/"S2_spatial_done.json",dict(status="complete",records=len(results),
        max_replay_difference=maxerr,checkpoint_sha256=file_hash(checkpoint),
        source_sha256=file_hash(Path(__file__)),records_sha256=file_hash(path)))
    print("COMPLETE",fold,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("fold",choices=ed.FOLDS)
    main(p.parse_args().fold)
