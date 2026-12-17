"""Post-training descriptive prior quality; not used for training or checkpoint selection."""
import json
from pathlib import Path
import numpy as np
from cvgte.training import read_jsonl,atomic_json
from cvgte.xyz_prior_data import cached_prior
from cvgte.evaluation import average_precision,summary
ROOT=Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project');BASE=ROOT/'outputs/dino_xyz_v1';OUT=ROOT/'outputs/dino_xyz_prior_gt_v1'
records=read_jsonl(ROOT/'outputs/gazelle_prior_v1/manifest.jsonl')
labels={r['sample_id']:r for r in read_jsonl(json.loads((BASE/'prepare_summary.json').read_text())['gt_labels2d_path'])}
result={}
for split in ('train','val','test'):
    argmax_error=[];centroid_error=[];scores=[];binary=[];entropy=[];no_prior_location=0
    for record in records:
        if record['split']!=split:continue
        prior=cached_prior(record['prior_cache_path']);label=labels[record['sample_id']]
        for c,valid in enumerate(prior['prior_valid']):
            if not valid:
                no_prior_location+=int(label['location_valid'][c]);continue
            if label['inout_valid'][c]:scores.append(float(prior['inout_probability'][c]));binary.append(bool(label['inout'][c]))
            heat=prior['heatmap'][c].astype(np.float64);distribution=heat/max(heat.sum(),1e-12)
            entropy.append(float(-(distribution*np.log(np.maximum(distribution,1e-12))).sum()/np.log(heat.size)))
            if not label['location_valid'][c]:continue
            y,x=np.unravel_index(np.argmax(heat),heat.shape)
            argmax=np.array([(x+.5)/heat.shape[1],(y+.5)/heat.shape[0]])
            xx=(np.arange(heat.shape[1])+.5)/heat.shape[1];yy=(np.arange(heat.shape[0])+.5)/heat.shape[0]
            centroid=np.array([(distribution.sum(0)*xx).sum(),(distribution.sum(1)*yy).sum()])
            target=np.asarray(label['uv'][c],float)
            argmax_error.append(float(np.linalg.norm(argmax-target)));centroid_error.append(float(np.linalg.norm(centroid-target)))
    result[split]=dict(argmax_2d_normalized=summary(argmax_error),centroid_2d_normalized=summary(centroid_error),
        inout_ap_head_available_only=average_precision(binary,scores),inout_head_available_views=len(scores),
        normalized_heatmap_entropy=summary(entropy),location_views_missing_prior=no_prior_location)
original=json.loads((BASE/'gt/history.json').read_text());new=json.loads((OUT/'gt/history.json').read_text())
order_match=all(a['order_sha256']==b['order_sha256'] for a,b in zip(original,new))
comparison=json.loads((OUT/'comparison.json').read_text())
old_run=json.loads((BASE/'gt/run.json').read_text());new_run=json.loads((OUT/'gt/run.json').read_text())
old_best=original[old_run['best_epoch']-1];new_best=new[new_run['best_epoch']-1]
report=dict(split_prior_quality=result,training_order_matches_original_on_common_epochs=order_match,
    original_best_validation_components=old_best['val'],prior_best_validation_components=new_best['val'],
    original_best_checkpoint_epoch=old_best['epoch'],prior_best_checkpoint_epoch=new_best['epoch'],
    original_best_epoch_training_components=old_best['train'],prior_best_epoch_training_components=new_best['train'],
    original_final_epoch_training_components=original[-1]['train'],prior_final_epoch_training_components=new[-1]['train'],
    original_final_epoch_validation_components=original[-1]['val'],prior_final_epoch_validation_components=new[-1]['val'],
    checkpoint_selected_by='total validation localization+BCE+0.1front, unchanged from original',
    note='Post-training 2D descriptive diagnostic only, including train/val/test. Argmax and centroid are image-plane estimates, not 3D predictions; no additional fitting or test-based checkpoint selection.')
atomic_json(OUT/'evaluation/prior_quality.json',report);print(json.dumps(report),flush=True)
