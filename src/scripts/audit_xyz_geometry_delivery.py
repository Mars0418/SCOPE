"""Post-run generated delivery audit. Does not mutate frozen model/source protocol."""
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from cvgte.xyz_geometry_experiment import artifact_lock,OUTPUT,ROOT
from cvgte.training import atomic_json,read_jsonl,file_hash
from cvgte.evaluation import metrics_for

OUT=OUTPUT;dest=OUT/'evaluation'
checkpoint=torch.load(OUT/'gt/best.pt',map_location='cpu',weights_only=True)
lock=artifact_lock(OUT)
if checkpoint.get('artifact_lock')!=lock:raise RuntimeError('Final source/input/label artifact lock changed')
smoke=json.loads((OUT/'smoke.json').read_text())
if smoke.get('artifact_lock')!=lock or not smoke['passed']:raise RuntimeError('Final smoke lock differs from trained model')
rows=read_jsonl(OUT/'manifest.jsonl');predictions=read_jsonl(dest/'predictions_gt.jsonl')
expected=[r['sample_id'] for r in rows if r['split']=='test']
if [r['sample_id'] for r in predictions]!=expected or len(set(expected))!=582:raise RuntimeError('Final predictions not locked582')
baseline=read_jsonl(ROOT/'outputs/dino_xyz_v1/evaluation/predictions_gt.jsonl')
prior=read_jsonl(ROOT/'outputs/dino_xyz_prior_gt_v1/evaluation/predictions_gt.jsonl')
if {r['sample_id'] for r in baseline}!={r['sample_id'] for r in predictions} or {r['sample_id'] for r in prior}!={r['sample_id'] for r in predictions}:
    raise RuntimeError('Comparison not same582 samples')
metrics={name:metrics_for(values,'raw_calibration_unit') for name,values in [('baseline',baseline),('heatmap_prior',prior),('geometry',predictions)]}
with np.load(rows[0]['geometry_cache_path']) as a:
    if a['candidate_xyz'].shape!=(2048,3):raise RuntimeError('Unexpected candidate count')
    if any('eye' in key or 'gaze' in key for key in a.files):raise RuntimeError('Forbidden geometry-cache input field')
coverage=json.loads((OUT/'coverage.json').read_text())
image_reports=[]
for path in sorted((dest/'montages').glob('*.png'))+[dest/'training_curves.png']:
    with Image.open(path) as image:
        image.verify()
    with Image.open(path) as image:
        report=dict(path=str(path),size=list(image.size),mode=image.mode,
            nonconstant_pixels=bool(np.asarray(image).std()>1),sha256=file_hash(path))
        if not report['nonconstant_pixels']:raise RuntimeError('Blank visualization')
        image_reports.append(report)
result=dict(status='complete',frozen_artifact_lock_matches=True,checkpoint_epoch=checkpoint['epoch'],
    train_counts={s:sum(r['split']==s for r in rows) for s in ('train','val','test')},prediction_count=len(predictions),
    test_ids_match_baseline_and_prior=True,metrics=metrics,
    percent_3d_improvement_vs_baseline=100*(1-metrics['geometry']['distance_3d']['mean']/metrics['baseline']['distance_3d']['mean']),
    percent_2d_improvement_vs_baseline=100*(1-metrics['geometry']['distance_2d_normalized']['mean']/metrics['baseline']['distance_2d_normalized']['mean']),
    depth_failures_from_full_coverage=coverage['depth_failures'],depth_alignment_max=float(coverage['returned_RT_max_error']['p95']),
    image_file_checks=image_reports,visual_QA_note='Server-side PNG decode/dimensions/nonblank verified; no interactive human review yet',
    primary_output='Locked probability expectation, MAP is diagnostic only',
    checkpoint_sha256=file_hash(OUT/'gt/best.pt'),prediction_sha256=file_hash(dest/'predictions_gt.jsonl'),
    comparison_note='Whole strategy comparison: geometry model changes fusion, depth inputs and distribution term; not isolated proof of depth or CE causality')
atomic_json(OUT/'delivery_audit.json',result)
print(json.dumps(result),flush=True)
