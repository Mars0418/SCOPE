"""Reuse the exact frozen pooled split and inputs; do not rebuild the data."""
import json
import shutil
from pathlib import Path

from cvgte import factorial_inputs as fi, factorial_train as ft
from cvgte.training import atomic_json, file_hash
from experiments.mvgt_mixed_split_v1 import inputs as parent
from experiments.mvgt_pure2d_v1 import run as pure

ROOT = parent.ROOT
OUT = ROOT / 'outputs/mvgt_mixed_best3d_v1'
FOLD = 'mixed'
NODES = ['gpu01', 'gpu03']
SEEDS = [42, 43]
VARIANTS = {**fi.VARIANTS, **pure.VARIANTS}
POLICY = dict(
    variants=VARIANTS, training_seeds=SEEDS, training_runs=24,
    split='exact immutable mvgt_mixed_split_v1 split, seed42, 1720/215/215',
    ratios=[.8, .1, .1], unit='complete synchronized six-view sample',
    subject_grouping=False, temporal_grouping=False,
    inputs='reuse original mixed split caches, train-only r0, head-box eyes, frozen GaT/Pi3X/SigLIP2, round ray/WSE1200',
    models='unchanged old scorer / 128-channel PersonViewScorer; no additional occlusion or interaction modules',
    supervision='original F01-F08 loss and F09-F12 pure2D distribution loss; all 10 KL+BCE',
    pure2d_eligibility='same parent localization eligibility, computed from fixed labels and geometry, not predictions',
    optimizer=dict(name='Adam', learning_rate=1e-4, batch_size=8, epochs=100, patience=10),
    selection='minimum validation global_mean 3D Euclidean error (cm), all usable validation samples with valid 3D GT',
    early_stopping='10 consecutive epochs without strict validation-3D improvement; earliest wins ties',
    checkpoints=['best_3d.pt', 'best_loss.pt', 'last.pt'],
    evaluation='test only after training; official result uses best_3d.pt; global_mean primary, argmax secondary',
    allowed_nodes=NODES, global_gpu_limit=2,
    scheduling='account-wide queue audit and registry lock; two serialized GPU lanes including preflight and evaluation',
    units='cm')

rows = parent.rows
cached = parent.cached
audit_table = parent.audit_table
supervision_labels = parent.supervision_labels


def sources():
    return {str(p.relative_to(ROOT)): file_hash(p)
            for p in sorted(Path(__file__).parent.glob('*.py'))}


def freeze():
    parent.verify(prepared=True)
    pure.verify(require_audit=False)
    OUT.mkdir(parents=True, exist_ok=True)
    p = dict(policy=POLICY, sources=sources(),
             parent_protocol_sha256=file_hash(parent.OUT/'protocol.json'),
             prepared_sha256=file_hash(parent.DATA/'prepared.json'),
             pure_protocol_sha256=file_hash(pure.OUT/'protocol.json'),
             manifest_sha256=file_hash(parent.DATA/'manifest.jsonl'),
             split_audit=json.loads((parent.OUT/'split_audit.json').read_text()))
    path = OUT/'protocol.json'
    if path.exists():
        assert json.loads(path.read_text()) == p, 'Frozen new experiment changed'
    else:
        for rel in p['sources']:
            dest = OUT/'source_snapshot'/rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT/rel, dest)
        atomic_json(path, p)
    return p


def verify():
    parent.verify(prepared=True)
    p = json.loads((OUT/'protocol.json').read_text())
    assert p['policy'] == POLICY and p['sources'] == sources()
    assert p['parent_protocol_sha256'] == file_hash(parent.OUT/'protocol.json')
    assert p['prepared_sha256'] == file_hash(parent.DATA/'prepared.json')
    assert p['pure_protocol_sha256'] == file_hash(pure.OUT/'protocol.json')
    assert p['manifest_sha256'] == file_hash(parent.DATA/'manifest.jsonl')
    original = json.loads((pure.OUT/'protocol.json').read_text())
    assert original['sources'] == pure.sources()
    return p


class Dataset(parent.Dataset):
    def __init__(self, rows, fold, variant, labels=None):
        equivalent = pure.PARENTS.get(variant, variant)
        super().__init__(rows, fold, equivalent, labels)
        self.variant, self.spec = variant, VARIANTS[variant]

    def batch(self, indices, device):
        x, y, ids = super().batch(indices, device)
        if y is not None and self.spec['supervision'] == 'pure_gt2d':
            y['paired_localization'] = ft.targets(y, x, '2d')[1]
        return x, y, ids


def targets(labels, cache, supervision):
    if supervision == 'pure_gt2d':
        matched = dict(labels, paired_localization=ft.targets(labels, cache, '2d')[1])
        return pure.targets(matched, cache)
    return ft.targets(labels, cache, supervision)


def loss(prediction, labels, cache, supervision):
    if supervision == 'pure_gt2d':
        assert 'paired_localization' in labels
        return pure.loss(prediction, labels, cache)
    return ft.loss(prediction, labels, cache, supervision)
