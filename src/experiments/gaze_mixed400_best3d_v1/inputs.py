"""User-requested checkpoint amendment; reuse immutable mixed400 inputs."""
import json
import shutil
from pathlib import Path
from cvgte.training import atomic_json,file_hash
from experiments.gaze_mixed400_v1 import inputs as parent

ROOT=parent.ROOT
OUT=ROOT/'outputs/gaze_mixed400_best3d_v1'
FOLD=parent.FOLD
FOLDS=parent.FOLDS
NODES=parent.NODES
SEEDS=parent.SEEDS
VARIANTS=parent.VARIANTS
PREPARED=parent.OUT/FOLD/'prepared.json'
POLICY=dict(parent.POLICY,
    selection='minimum validation global_mean 3D Euclidean distance in cm over all usable validation samples with valid 3D GT; earliest wins ties',
    early_stopping='10 consecutive epochs without strict validation-3D improvement',
    checkpoints=['best_3d.pt','best_loss.pt','last.pt'],
    evaluation='official test results use best_3d.pt; best_loss.pt is diagnostic only; no test-based selection',
    validation_reporting='epoch0 and every epoch: loss, 3D/2D distance, in/out AP, counts and timing',
    amendment='2026-10-23 user replaces validation-loss selection before training started; no change to model, loss, split, candidates or seeds',
    input_cache='Reuse ongoing gaze_mixed400_v1 input preparation, verified by protocol and prepared manifest hashes')

rows=parent.rows
Dataset=parent.Dataset
cached=parent.cached
audit_table=parent.audit_table
supervision_labels=parent.supervision_labels
split_audit=parent.split_audit

def sources():
    return {str(p.relative_to(ROOT)):file_hash(p) for p in sorted(Path(__file__).parent.glob('*.py'))}

def freeze():
    parent.verify(prepared=False);OUT.mkdir(parents=True,exist_ok=True)
    p=dict(policy=POLICY,sources=sources(),input_parent_protocol=file_hash(parent.OUT/'protocol.json'),
        split_audit=split_audit())
    path=OUT/'protocol.json'
    if path.exists():assert json.loads(path.read_text())==p,'Frozen best3d revision changed'
    else:
        for rel in p['sources']:
            dest=OUT/'source_snapshot'/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/rel,dest)
        atomic_json(path,p)

def verify(fold=FOLD,prepared=True,deep=False):
    parent.verify(fold,prepared,deep)
    p=json.loads((OUT/'protocol.json').read_text())
    assert p['policy']==POLICY and p['sources']==sources()
    assert p['input_parent_protocol']==file_hash(parent.OUT/'protocol.json')
    return p
