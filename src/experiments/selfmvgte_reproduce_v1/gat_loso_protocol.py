"""Freeze the Table1 main-method protocol after source-only teacher selection."""
import copy
import json
import shutil
from pathlib import Path

from experiments.selfmvgte_paper_v2.common import ROOT,atomic,digest
from . import gat_loso_inputs as inputs
from . import loso_protocol as reference
from .metrics import TARGETS
from .splits import SCENES

OUT=inputs.MAIN
SEEDS=[42,43]
prohibit_gaze_GT=reference.prohibit_gaze_GT
POLICY=copy.deepcopy(reference.POLICY)
POLICY.update(scope='Table1 GaT-token teacher main-method independent reproduction',published_reference=TARGETS,
    teacher='source-validation-selected GF15 + GF/VAT8 GaT-token Gaze-LLE; fixed before MVGT 3D training',
    source_teacher_selection='source validation only; manifests, checkpoint and pseudo-label hashes fixed in teacher_binding.json',
    pseudo_label_masks='location: visible head, teacher inout>=.5 and angle<=30deg; in/out: all visible heads',
    mask_disclosure='Paper describes angular reliability filtering but does not detail its treatment of out-of-frame in/out scores; the two masks are explicit here.',
    target_numerics='Eq17 conditional softmax within the unchanged ROI; cancels the global denominator and prevents underflow. No target/threshold/hyperparameter change; frozen reference retains original arithmetic.',
    runtime_memory='NUMPY_MADVISE_HUGEPAGE=0: disable optional NumPy huge-page advice to prevent observed kernel compaction stalls; no change to arrays or loss')


def source_hashes():
    hashes=reference.source_hashes()
    for name in ['gat_loso_inputs.py','gat_loso_protocol.py','gat_loso_run.py','gat_loso_objective.py','run_allocated.py']:
        path=Path(__file__).parent/name
        hashes[str(path.relative_to(ROOT/'src'))]=digest(path)
    return hashes


def specification():
    inputs.verify()
    numerical_check=inputs.BASE/'stable_target_preflight/summary.json'
    checked=json.loads(numerical_check.read_text())
    assert checked['status']=='passed' and checked['cases']==6450
    assert checked['objective_source_sha256']==digest(Path(__file__).parent/'gat_loso_objective.py')
    return dict(policy=POLICY,sources=source_hashes(),teacher_binding_sha256=digest(OUT/'teacher_binding.json'),
        stable_target_preflight_sha256=digest(numerical_check),
        teacher_pseudo_sha256=digest(OUT/'teacher/pseudo.jsonl'),teacher_selection_sha256=digest(OUT/'teacher/selection.json'),
        input_prepared_sha256=digest(inputs.OUT/'prepared.json'),input_audit_sha256=digest(inputs.OUT/'audit.json'),
        split_audit_sha256=digest(inputs.BASE/'loso/split_audit.json'),
        manifests={fold:digest(inputs.BASE/'loso'/fold/'manifest.jsonl') for fold in SCENES})


def freeze():
    spec=specification();OUT.mkdir(parents=True,exist_ok=True)
    path=OUT/'protocol.json'
    if path.exists():assert json.loads(path.read_text())==spec,'main-method frozen protocol changed'
    else:
        for relative in spec['sources']:
            target=OUT/'source_snapshot'/relative;target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(ROOT/'src'/relative,target)
        atomic(path,spec)
    return spec


def verify():
    stored=json.loads((OUT/'protocol.json').read_text())
    assert stored==specification(),'main-method frozen protocol changed'
    return stored
