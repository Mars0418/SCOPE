"""Freeze the original-teacher LOSO reference before any held-out evaluation."""
import builtins
import contextlib
import io
import json
import shutil
from pathlib import Path

from experiments.selfmvgte_paper_v2.common import ROOT, atomic, digest
from . import loso_inputs as inputs
from .splits import SCENES

OUT = inputs.BASE/'original_teacher_loso_v1'
SEEDS = [42,43]
POLICY = dict(scope='Table5 original Gaze-LLE pseudo-label reference; not the final GaT-token Table1 method',
    published_reference=dict(distance_3d_cm=76.26,distance_2d=.112,inout_ap=.896,angular_error_degrees=13.00),
    seeds=SEEDS,folds=SCENES,teacher='public Gaze-LLE DINOv2 ViT-L GF+VAT frozen weight; cached 2D pseudo labels',
    geometry=inputs.POLICY,backbone='frozen 1024-channel DINOv2 ViT-L features, 448x448 images',
    scorer='paper-v2 independent implementation: depth6->64->64, pooled2112->256->256->1; disclosed widths',
    soft_occlusion='sigmoid((normalized_surface_delta+.05)/.15)',
    target='Eq14-17: softmax(-UV_squared/.01), view mean, ROI>.2*max; softmax(-min_abs_depth/.05) inside ROI',
    loss='10 KL(target||prediction) + BCE(soft teacher inout, learned_probability*geometric_gate)',
    gate='gamma x/y/z=10, camera-z in metres',
    supervision='pseudo labels only in training and validation; no MVGT GT is opened until selected checkpoint is frozen',
    optimizer=dict(name='Adam',lr=1e-4,batch_size=8,epochs=100,patience=10),
    checkpoint='minimum validation pseudo loss; earliest exact tie; same loss controls early stopping',
    reporting='four-scene equal-weight macro per seed; mean/population std over seeds, pooled result separately',
    engineering_choices=['bbox median depth','finite DA3 P99 extent','head margin .15m','CNN channel widths',
        'Adam1e-4/batch8/100epochs/patience10','subject validation split','raw-image 2D plane and both angle definitions'],
    allowed_nodes=['gpu03','gpu07'],global_gpu_limit=16)


def source_hashes():
    base=Path(__file__).parent
    paths=[base/n for n in ['loso_inputs.py','loso_protocol.py','loso_run.py','metrics.py','splits.py']]
    paths += [ROOT/'src/experiments/selfmvgte_paper_v2'/n for n in ['model.py','common.py']]
    paths += [ROOT/'src/cvgte'/n for n in ['model.py','geometry.py','preprocess.py']]
    return {str(p.relative_to(ROOT/'src')):digest(p) for p in paths}


def freeze():
    inputs.verify()
    OUT.mkdir(parents=True,exist_ok=True)
    p=dict(policy=POLICY,sources=source_hashes(),input_prepared_sha256=digest(inputs.OUT/'prepared.json'),
        input_audit_sha256=digest(inputs.OUT/'audit.json'),split_audit_sha256=digest(inputs.BASE/'loso/split_audit.json'),
        manifests={fold:digest(inputs.BASE/'loso'/fold/'manifest.jsonl') for fold in SCENES},
        teacher_weights_sha256=digest(ROOT/'models/gazelle_dinov2_vitl14_inout.pt'))
    path=OUT/'protocol.json'
    if path.exists():
        assert json.loads(path.read_text())==p,'frozen original-teacher protocol changed'
    else:
        for rel in p['sources']:
            dest=OUT/'source_snapshot'/rel;dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(ROOT/'src'/rel,dest)
        atomic(path,p)
    return p


def verify():
    p=json.loads((OUT/'protocol.json').read_text())
    assert p['policy']==POLICY and p['sources']==source_hashes()
    inputs.verify()
    assert p['input_prepared_sha256']==digest(inputs.OUT/'prepared.json')
    assert p['input_audit_sha256']==digest(inputs.OUT/'audit.json')
    assert p['split_audit_sha256']==digest(inputs.BASE/'loso/split_audit.json')
    assert p['manifests']=={fold:digest(inputs.BASE/'loso'/fold/'manifest.jsonl') for fold in SCENES}
    assert p['teacher_weights_sha256']==digest(ROOT/'models/gazelle_dinov2_vitl14_inout.pt')
    return p


@contextlib.contextmanager
def prohibit_gaze_GT():
    """Actual I/O guard, not just a statement in a manifest."""
    originals={builtins:builtins.open,io:io.open}
    def guarded(original):
        def call(file,*args,**kwargs):
            name=str(file)
            if any(token in name for token in ['evaluation_only.jsonl','labels2d.jsonl','labels_train.jsonl','labels_val.jsonl',
                                              '/triangulate_3d/','/mvgt/Annotations/']):
                raise RuntimeError('MVGT GT file access prohibited in input preparation/training/validation: '+name)
            return original(file,*args,**kwargs)
        return call
    try:
        for module,original in originals.items():module.open=guarded(original)
        yield
    finally:
        for module,original in originals.items():module.open=original
