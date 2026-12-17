"""Small CPU-only integration check; no checkpoint training or new candidates."""
import json
import time
import hashlib
from pathlib import Path
import torch
from .model import PersonCandidateModel
from .adapter import adapt_fixture, adapt_labels
from .loss import joint_loss, angular_degrees, decode

def main():
    from experiments.c0500_ray_v1.data import Dataset
    from experiments.c0500_ray_v1.common import VARIANTS
    torch.set_num_threads(1)
    root=Path("/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project")
    results=[]
    for name,fold in [("MVGT","Lab"),("GFIE","official")]:
        start=time.time();ds=Dataset(name,fold,VARIANTS["R5"],"train")
        idx=ds.usable_indices()[:1]
        if len(idx)!=1:raise RuntimeError("Missing real smoke sample")
        x,y,ids=ds.batch(idx,"cpu")
        c=adapt_fixture(x,[ds.rows[int(i)] for i in idx],name)
        torch.manual_seed(42);model=PersonCandidateModel()
        out=model(c);loss,detail=joint_loss(out,adapt_labels(y),c);loss.backward()
        assert torch.isfinite(loss)
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        assert not out["appearance_mask"][~c["view_mask"]].any()
        assert not (out["appearance_mask"] & out["occluded"]).any()
        assert not (out["appearance_mask"] & out["depth_unknown"]).any()
        assert all(torch.isfinite(decode(out,c,k)).all() for k in ["global_mean","argmax","local_mean"])
        results.append(dict(dataset=name,fold=fold,sample_ids=ids,train_manifest_rows=len(ds.rows),
             real_views=c["view_mask"].sum(1).tolist(),candidates=out["candidate_mask"].sum(1).tolist(),
             appearance_views=int(out["appearance_mask"].sum()),occluded_views=int(out["occluded"].sum()),
             unknown_depth_views=int(out["depth_unknown"].sum()),loss=float(loss),
             gradients="finite",seconds=time.time()-start,
             status="forward_backward_only; random weights; historical R5 candidate fixture, NOT new experiment"))
    directory=root/"src/experiments/person_candidate_gated_v1"
    report=dict(status="passed",real_fixtures=results,source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in directory.glob("*.py")},
                gpu_used=False,training_submitted=False)
    dest=root/"outputs/person_candidate_gated_v1/verification"
    dest.mkdir(parents=True,exist_ok=True)
    (dest/"real_smoke.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=="__main__":main()
