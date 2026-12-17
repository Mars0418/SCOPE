"""Second-priority experiment (2026-10-29): stabilised optimisation and training-time initial-direction
perturbation on MVGT four-fold, B0 architecture unchanged. GFIE deferred: must use full official frames."""
from pathlib import Path
import hashlib,numpy as np
from experiments.c0400_ablation_v1.common import ROOT,Config as AConfig,write,load,sha,now
OUT=ROOT/"outputs/stable_dirpert_v1"
FOLDS=["Commons","Kitchen","Lab","Shop"];SEEDS=[42,43,44]
NCOPY=4;MAXDEG=20.;P_ORIGINAL=.2
VARIANTS={"T0":dict(perturb=False),"T1":dict(perturb=True)}
OPT=dict(name="AdamW",lr=3e-5,weight_decay=1e-2,warmup_epochs=1,schedule="cosine to 0 over max_epochs",ema_decay=.998,
         max_epochs=60,patience=10,batch=8,selection="EMA weights; min val global-mean 3D (best_3d) and min val loss (best_loss)")
unit=lambda v:np.asarray(v,float)/np.linalg.norm(v)
def h(*a):return int.from_bytes(hashlib.sha256(":".join(map(str,a)).encode()).digest()[:8],"little")
def perturb(d,sid,k):
 """Copy k of sample sid: angle ~ U(0,MAXDEG), axis uniform in the plane orthogonal to d."""
 d=unit(d);rng=np.random.default_rng(h("dirpert",sid,k));deg=float(rng.uniform(0,MAXDEG))
 a=rng.normal(size=3);a-=(a@d)*d;a=unit(a);t=np.radians(deg)
 return unit(d*np.cos(t)+np.cross(a,d)*np.sin(t)),deg
def base_cfg(fold,seed):
 # Ablation Config only admits seeds 42/43; inputs do not depend on seed, so override it after validation.
 c=AConfig("MVGT",fold,"B0",42);object.__setattr__(c,"seed",seed);return c
def cache(fold,sid,k):return OUT/"inputs"/fold/f"copy{k}"/(sid.replace("/","__")+".npz")
def run_dir(fold,variant,seed):return OUT/"runs"/fold/variant/f"seed{seed}"
