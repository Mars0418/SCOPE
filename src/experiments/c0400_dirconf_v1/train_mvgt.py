"""MVGT C0400-DC on the frozen C0400 four-fold pipeline (KL). Identical to loss_compare_loso_v1 KL except model (DCScorer) and confidence input.
python -m experiments.c0400_dirconf_v1.train_mvgt task   (SLURM_ARRAY_TASK_ID -> (fold,seed))
python -m experiments.c0400_dirconf_v1.train_mvgt preflight <fold> [cpu|cuda]"""
import os,sys,json,fcntl,inspect,textwrap
TASKS=[(f,s) for f in ["Commons","Kitchen","Lab","Shop"] for s in [42,43]]
if len(sys.argv)>1 and sys.argv[1]=="task":
    f,s=TASKS[int(os.environ["SLURM_ARRAY_TASK_ID"])];os.environ.update(MVGT_LOSO_FOLD=f,TASK_SEED=str(s))
if len(sys.argv)>2 and sys.argv[1]=="preflight":os.environ["MVGT_LOSO_FOLD"]=sys.argv[2]
import numpy as np,torch
from cvgte.training import atomic_json,file_hash,seed_everything
from experiments.gaze_mixed400_best3d_v1 import run as r
from . import inputs_mvgt as inp
from .model import DCScorer
_build_c0400=r.build_model
def build_model(variant,seed):
    assert variant=="C0400";spec=inp.VARIANTS[variant]
    args=dict(rounds=spec["rounds"],occlusion=spec["occlusion"],semantic_dim=1152,dimension=128,heads=4,gate_gamma=10.,absolute=spec["absolute"],cone=spec["cone"])
    seed_everything(seed);return DCScorer(**args),args,f"C0400-DC (zero-init confidence path), C0400 parameters identical to seed {seed}"
r.inp=inp;r.OUT=inp.OUT;r.FOLDS=inp.FOLDS;r.VARIANTS=inp.VARIANTS;r.Dataset=inp.Dataset;r.supervision_labels=inp.supervision_labels
r.run_dir=lambda fold,variant,seed:inp.OUT/f"seed{seed}"/variant;r.build_model=build_model

def preflight(device="cuda"):
    """real fold-train batch: DC==C0400 bitwise at init (same seed), finite loss/grads, new params get gradient, loss decreases over 8 steps."""
    torch.set_num_threads(4)
    train=[x for x in inp.rows() if x["split"]=="train"];labels=inp.supervision_labels(inp.FOLD,train)
    data=inp.Dataset(train,inp.FOLD,"C0400",labels);idx=data.usable_indices()[:8];x,y,ids=data.batch(idx,device)
    for split in ["train","val","test"]:   # every usable sample has a confidence
        rs=[q for q in inp.rows() if q["split"]==split];d=inp.Dataset(rs,inp.FOLD,"C0400");C=inp.conf()
        miss=[rs[i]["sample_id"] for i in d.usable_indices() if rs[i]["sample_id"] not in C];assert not miss,(split,len(miss))
    rep={}
    for seed in [42,43]:
        dc,_,_=build_model("C0400",seed);base,_,_=_build_c0400("C0400",seed);dc=dc.to(device);base=base.to(device)
        sd=base.state_dict();assert all(torch.equal(sd[k],dc.state_dict()[k]) for k in sd)
        with torch.no_grad():
            p,q=dc(x),base(x)
            for k in ["probabilities","gaze_xyz_m","inout_probability","auxiliary_direction"]:assert torch.equal(p[k],q[k]),k
            assert torch.equal(r.loss(p,y,x,1.)[0],r.loss(q,y,x,1.)[0])
        opt=torch.optim.Adam(dc.parameters(),1e-4)
        with torch.no_grad():before=float(r.loss(dc(x),y,x,1.)[0])
        gn={}
        for i in range(8):
            opt.zero_grad();v=r.loss(dc(x),y,x,1.)[0];assert torch.isfinite(v);v.backward()
            assert all(p.grad is None or torch.isfinite(p.grad).all() for p in dc.parameters())
            if i==1:gn=dict(alpha=[float(b.width_alpha.grad) for b in dc.blocks],emb_last=float(dc.confidence_embedding[2].weight.grad.norm()))
            opt.step()
        with torch.no_grad():after=float(r.loss(dc(x),y,x,1.)[0])
        assert np.isfinite(before) and after<before and all(abs(a)>0 for a in gn["alpha"]) and gn["emb_last"]>0,(before,after,gn)
        rep[seed]=dict(bitwise_equal_init=True,before=before,after=after,grad_step2=gn)
        print("DCONF_PREFLIGHT",inp.FOLD,seed,device,before,after,json.dumps(gn),flush=True)
    return dict(status="passed",device=device,fold=inp.FOLD,samples=ids,conf=x["direction_confidence"].tolist(),results=rep)

def evaluate_bestloss(fold,variant,seed):
    src=textwrap.dedent(inspect.getsource(r.evaluate))
    for a,b in [("out=d/\x27evaluation\x27","out=d/\x27evaluation_bestloss\x27"),("d/\x27best_3d.pt\x27","d/\x27best_loss.pt\x27"),
                ("expected=min(history,key=lambda h:h[\x27val\x27][\x27distance_3d_cm\x27])","expected=min(history,key=lambda h:h[\x27val\x27][\x27loss\x27])"),
                ("selected_checkpoint=\x27best_3d.pt\x27,checkpoint_metric=selection.METRIC","selected_checkpoint=\x27best_loss.pt\x27,checkpoint_metric=\x27validation_total_loss\x27")]:
        assert src.count(a)==1,a;src=src.replace(a,b)
    src=src.replace("assert c[\x27checkpoint_metric\x27]==selection.METRIC","pass").replace("def evaluate(","def evaluate_bestloss_(")
    ns=dict(r.__dict__);exec(compile(src,"evaluate_bestloss","exec"),ns);ns["evaluate_bestloss_"](fold,variant,seed)

if __name__=="__main__":
    if sys.argv[1]=="preflight":
        rep=preflight(sys.argv[3] if len(sys.argv)>3 else "cpu");atomic_json(inp.BASE/f"preflight_cpu_{inp.FOLD}.json",rep);sys.exit()
    torch.set_num_threads(2);inp.OUT.mkdir(parents=True,exist_ok=True)
    with (inp.BASE/f"freeze_{inp.FOLD}.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);inp.freeze()
        if not (inp.OUT/"preflight.json").exists():
            rep=preflight("cuda");rep["protocol_sha256"]=file_hash(inp.OUT/"protocol.json");atomic_json(inp.OUT/"preflight.json",rep)
    seed=int(os.environ["TASK_SEED"]);r.train(inp.FOLD,"C0400",seed);r.evaluate(inp.FOLD,"C0400",seed);evaluate_bestloss(inp.FOLD,"C0400",seed)
    print("DCONF_DONE",inp.FOLD,seed,flush=True)
