"""Read-only source/actual-model audit, emitted as generated run metadata."""
import json
from pathlib import Path
from cvgte.training import atomic_json,file_hash
ROOT=Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project');OUT=ROOT/'outputs/dino_xyz_geometry_gt_v1'
assets=json.loads((ROOT/'outputs/assets/manifest.json').read_text())['assets']['da3']
weights=ROOT/'models/da3-large-1.1/model.safetensors'
if not weights.exists():raise RuntimeError('Actual DA3 weights path differs; inspect before audit')
actual=file_hash(weights)
info=dict(actual_model_directory=str(weights.parent),actual_weights=str(weights),actual_weights_sha256=actual,
    assets_manifest_da3=assets,manifest_matches_actual_weights=actual==assets['sha256'],
    source_hashes={str(p.relative_to(ROOT)):file_hash(p) for p in
        [weights.parent/'config.json',ROOT/'src/vendor/depth-anything-3/src/depth_anything_3/api.py',
         ROOT/'src/vendor/depth-anything-3/src/depth_anything_3/utils/pose_align.py']},
    direct_prepare_summary_reference=str(ROOT/'outputs/dino_xyz_v1/prepare_summary.json'),
    actual_gt2d_labels=json.loads((ROOT/'outputs/dino_xyz_v1/prepare_summary.json').read_text())['gt_labels2d_path'],
    training_gt3d=False,eye_input=False,depth_scale_anchor='Input camera extrinsics only; DA3 align_to_input_ext_scale=True',
    summary_note='prepare_summary gt_labels2d_path currently denotes direct summary reference; training label_path resolves actual canonical GT2D file')
atomic_json(OUT/'actual_sources_audit.json',info);print(json.dumps(info),flush=True)
if not info['manifest_matches_actual_weights']:raise RuntimeError('Provenance manifest does not hash actual loaded weights')
