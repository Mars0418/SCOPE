"""Thin adapter: frozen no-noise C0400 four-fold inputs (gaze_visibility_count_v1) for a loss comparison (KL vs expected distance)."""
import os,json
from functools import lru_cache
from cvgte import factorial_inputs as fi,factorial_train as ft
from cvgte.training import atomic_json,file_hash
from experiments.gaze_visibility_count_v1 import inputs as parent
ROOT=fi.ROOT;BASE=ROOT/'outputs/loss_compare_loso_v1'
FOLDS=list(fi.FOLDS);FOLD=os.environ.get('MVGT_LOSO_FOLD','Commons');LOSS=os.environ.get('LOSS_KIND','kl')
assert FOLD in FOLDS and LOSS in ('kl','ed')
OUT=BASE/LOSS/FOLD;PREPARED=parent.OUT/FOLD/'prepared.json';SEEDS=[42,43]
VARIANTS={'C0400':dict(parent.VARIANTS['C0400'])}
POLICY=dict(inputs='frozen no-noise C0400 four-fold inputs (gaze_visibility_count_v1), unchanged',loss=LOSS,
    losses=dict(kl='10*KL(q3D||p)+BCE+(1-cos aux) [unchanged C0400]',ed='10*sum_i p_i*||X_i-G||/S + BCE + (1-cos aux); same mask/sample set as KL'),
    optimizer=dict(name='Adam',lr=1e-4,batch_size=8,epochs=100,patience='10 on validation 3D (training loop unchanged)'),
    checkpoints='best_loss.pt (primary, own validation loss, as historical baseline) and best_3d.pt (secondary)',
    seeds=SEEDS,folds=FOLDS,units='cm',created='2026-10-25 Claude cowork session')
supervision_labels=ft.supervision_labels
Dataset=parent.Dataset
def rows():return ft.ds.rows_for(FOLD)
def verify(fold=FOLD,prepared=True,deep=False):assert fold==FOLD;return parent.verify(fold)
@lru_cache(maxsize=256)
def cached(fold,sid):c=dict(fi.cached(fold,sid));c.update(parent.cached(fold,sid));return c
def audit_table(fold=FOLD):
    a=parent.audit_table(fold);return {k:dict(v,usable=v['budgets'].get('400',{}).get('usable',False),reason=v.get('reason')) for k,v in a.items()}
def freeze():
    OUT.mkdir(parents=True,exist_ok=True);p=dict(policy=POLICY,parent_protocol=file_hash(parent.OUT/'protocol.json'),parent_prepared=file_hash(PREPARED),fold=FOLD)
    path=OUT/'protocol.json'
    if path.exists():assert json.loads(path.read_text())==p
    else:atomic_json(path,p)
