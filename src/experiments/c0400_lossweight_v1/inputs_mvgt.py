"""Adapter: frozen no-noise C0400 four-fold inputs (gaze_visibility_count_v1), unchanged; only lambda_dir changes."""
import os,json
from functools import lru_cache
from cvgte import factorial_inputs as fi,factorial_train as ft
from cvgte.training import atomic_json,file_hash
from experiments.gaze_visibility_count_v1 import inputs as parent
ROOT=fi.ROOT;BASE=ROOT/'outputs/c0400_lossweight_v1/mvgt'
FOLDS=list(fi.FOLDS);FOLD=os.environ['MVGT_LOSO_FOLD'];LAM=float(os.environ['LW_LAMBDA'])
assert FOLD in FOLDS and LAM>0
TAG=f'lam{LAM:g}';OUT=BASE/TAG/FOLD;PREPARED=parent.OUT/FOLD/'prepared.json';SEEDS=[42];W_BCE=1.
VARIANTS={'C0400':dict(parent.VARIANTS['C0400'],direction_weight=LAM)}
POLICY=dict(inputs='frozen no-noise C0400 four-fold inputs (gaze_visibility_count_v1), unchanged',
    loss=f'10*KL(q3D||p) + 1*BCE + {LAM:g}*(1-cos(aux_direction, GT-input_eye))',lambda_dir=LAM,
    optimizer=dict(name='Adam',lr=1e-4,batch_size=8,max_epochs=100),
    early_stop='stop when >=10 epochs without validation-3D improvement AND >=10 epochs past best validation total loss',
    checkpoints='best_3d.pt (primary: min validation 3D), best_loss.pt (min validation total loss of this run), last.pt; val-KL-min epoch logged',
    seeds=SEEDS,fold=FOLD,units='cm',created='2026-10-26 c0400_lossweight_v1')
supervision_labels=ft.supervision_labels
class Dataset(parent.Dataset):
    def __init__(self,rows,fold,variant,labels=None):
        super().__init__(rows,fold,variant,labels);self.spec=VARIANTS[variant]
def rows():return ft.ds.rows_for(FOLD)
def verify(fold=FOLD,prepared=True,deep=False):assert fold==FOLD;return parent.verify(fold)
@lru_cache(maxsize=256)
def cached(fold,sid):c=dict(fi.cached(fold,sid));c.update(parent.cached(fold,sid));return c
def audit_table(fold=FOLD):
    a=parent.audit_table(fold);return {k:dict(v,usable=v['budgets'].get('400',{}).get('usable',False),reason=v.get('reason')) for k,v in a.items()}
def freeze():
    OUT.mkdir(parents=True,exist_ok=True)
    p=dict(policy=POLICY,parent_protocol=file_hash(parent.OUT/'protocol.json'),parent_prepared=file_hash(PREPARED),fold=FOLD)
    path=OUT/'protocol.json'
    if path.exists():assert json.loads(path.read_text())==p
    else:atomic_json(path,p)
