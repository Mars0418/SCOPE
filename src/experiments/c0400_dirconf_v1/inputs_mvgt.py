"""MVGT C0400-DC adapter: frozen no-noise C0400 four-fold inputs (gaze_visibility_count_v1), unchanged, plus a per-sample
direction confidence c (standardized log kappa from conf_mvgt.py, fitted on this fold TRAIN split only; train samples cross-fitted)."""
import os,json
from functools import lru_cache
import torch
from cvgte import factorial_inputs as fi,factorial_train as ft
from cvgte.training import atomic_json,file_hash
from experiments.gaze_visibility_count_v1 import inputs as parent
ROOT=fi.ROOT;BASE=ROOT/"outputs/c0400_dirconf_v1/mvgt"
FOLDS=list(fi.FOLDS);FOLD=os.environ.get("MVGT_LOSO_FOLD","Commons");TAG=os.environ.get("DC_TAG","dc")
assert FOLD in FOLDS
OUT=BASE/"runs"/TAG/FOLD;PREPARED=parent.OUT/FOLD/"prepared.json";SEEDS=[42,43]
CONF_PATH=BASE/f"confidence_{FOLD}.json"
VARIANTS={"C0400":dict(parent.VARIANTS["C0400"])}
POLICY=dict(inputs="frozen no-noise C0400 four-fold inputs (gaze_visibility_count_v1), unchanged; candidate generation unchanged",
    model="C0400-DC: confidence embedding added to gaze token + per-round soft-cone width exp(alpha_r*c); zero-init => identical to C0400 at init",
    confidence="conf_mvgt.py: vMF log-kappa on input-only features, fitted on fold train split only (train samples cross-fitted 5-fold); standardized by train mean/std, clipped +-3",
    loss="10*KL(q3D||p)+BCE+(1-cos aux) [unchanged C0400]",
    optimizer=dict(name="Adam",lr=1e-4,batch_size=8,epochs=100,patience="10 on validation 3D (training loop unchanged)"),
    checkpoints="best_loss.pt (primary, own validation loss, as baseline) and best_3d.pt (secondary)",
    seeds=SEEDS,folds=FOLDS,units="cm",created="2026-10-26 Claude session (c0400_dirconf_v1)")
supervision_labels=ft.supervision_labels
_CONF=None
def conf():
    global _CONF
    if _CONF is None:_CONF={k:v["c"] for k,v in json.load(open(CONF_PATH))["confidence"].items()}
    return _CONF
class Dataset(parent.Dataset):
    def batch(self,indices,device):
        x,y,ids=super().batch(indices,device);C=conf()
        missing=[i for i in ids if i not in C];assert not missing,("no confidence",missing[:3])
        x["direction_confidence"]=torch.tensor([C[i] for i in ids],dtype=torch.float32,device=device);return x,y,ids
def rows():return ft.ds.rows_for(FOLD)
def verify(fold=FOLD,prepared=True,deep=False):assert fold==FOLD;return parent.verify(fold)
@lru_cache(maxsize=256)
def cached(fold,sid):c=dict(fi.cached(fold,sid));c.update(parent.cached(fold,sid));return c
def audit_table(fold=FOLD):
    a=parent.audit_table(fold);return {k:dict(v,usable=v["budgets"].get("400",{}).get("usable",False),reason=v.get("reason")) for k,v in a.items()}
def freeze():
    OUT.mkdir(parents=True,exist_ok=True)
    p=dict(policy=POLICY,parent_protocol=file_hash(parent.OUT/"protocol.json"),parent_prepared=file_hash(PREPARED),fold=FOLD,
        confidence_sha256=file_hash(CONF_PATH),model_sha256=file_hash(__import__("pathlib").Path(__file__).with_name("model.py")))
    path=OUT/"protocol.json"
    if path.exists():assert json.loads(path.read_text())==p,"protocol changed"
    else:atomic_json(path,p)
