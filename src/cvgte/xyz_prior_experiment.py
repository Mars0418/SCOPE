"""GT-only fair XYZ-prior experiment; 3D labels are accessed only in evaluate."""
import argparse
import copy
import hashlib
import json
import os
import time
from pathlib import Path
import numpy as np
import torch
from .model_xyz import MultiViewXYZDecoder, normalized_projection
from .model_xyz_prior import MultiViewXYZPriorDecoder, PRIOR_INPUT_KEYS
from .xyz_prior_data import PriorDataset, prepare_prior, CachedOriginalGazelle
from .xyz_data import input_cache, load_images
from .xyz_experiment import CONFIG as BASE_CONFIG, run_epoch
from .training import atomic_json, file_hash, read_jsonl, seed_everything
from .evaluation import metrics_for, valid_point

ROOT=Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project')
BASE=ROOT/'outputs/dino_xyz_v1'
PRIOR=ROOT/'outputs/gazelle_prior_v1'
OUTPUT=ROOT/'outputs/dino_xyz_prior_gt_v1'
CONFIG=copy.deepcopy(BASE_CONFIG)
CONFIG['input_prior']='Frozen original GazeLLE full heatmap, inout probability and input head validity; residual 3-64-256 MLP'
CONFIG['supervision']='True 2D GT only; 3D and eye GT evaluation only'


def establish(output):
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    seed_everything(CONFIG['seed'])
    model=MultiViewXYZPriorDecoder(**CONFIG['model'])
    original=torch.load(BASE/'initial_state.pt',map_location='cpu',weights_only=True)
    incompatible=model.load_state_dict(original['state_dict'],strict=False)
    if incompatible.unexpected_keys or any(not k.startswith('prior_encoder.') for k in incompatible.missing_keys):
        raise RuntimeError('Unexpected initialization mismatch')
    for key,value in original['state_dict'].items():
        if not torch.equal(model.state_dict()[key],value): raise RuntimeError('Baseline parameter differs: '+key)
    path=output/'initial_state.pt'
    checkpoint=dict(state_dict=model.state_dict(),model_arguments=CONFIG['model'],seed=42)
    if path.exists():
        prior=torch.load(path,map_location='cpu',weights_only=True)
        if any(not torch.equal(v,prior['state_dict'][k]) for k,v in checkpoint['state_dict'].items()):
            raise RuntimeError('Existing prior initialization changed')
    else: torch.save(checkpoint,path)
    records=read_jsonl(PRIOR/'manifest.jsonl')
    result=dict(config=CONFIG,initial_state_sha256=file_hash(path),baseline_initial_sha256=file_hash(BASE/'initial_state.pt'),
        paired_manifest=str(PRIOR/'manifest.jsonl'),paired_manifest_sha256=file_hash(PRIOR/'manifest.jsonl'),
        original_manifest_sha256=file_hash(BASE/'manifest.jsonl'),prior_provenance=json.loads((PRIOR/'provenance.json').read_text()),
        gt_labels_path=json.loads((BASE/'prepare_summary.json').read_text())['gt_labels2d_path'],
        parameter_count=sum(p.numel() for p in model.parameters()),baseline_parameter_count=sum(v.numel() for v in original['state_dict'].values()),
        allowed_inputs=list(PRIOR_INPUT_KEYS),counts={s:sum(r['split']==s for r in records) for s in ('train','val','test')},
        source_sha256={name:file_hash(ROOT/'src/cvgte'/name) for name in
            ('model_xyz_prior.py','xyz_prior_data.py','xyz_prior_experiment.py','model_xyz.py','xyz_data.py','xyz_experiment.py')})
    result['gt_labels_sha256']=file_hash(result['gt_labels_path'])
    atomic_json(output/'comparison.json',result)
    return result


def load_model(output,device,trained=False):
    checkpoint=torch.load(Path(output)/('gt/best.pt' if trained else 'initial_state.pt'),map_location='cpu',weights_only=True)
    model=MultiViewXYZPriorDecoder(**checkpoint['model_arguments']).to(device)
    model.load_state_dict(checkpoint['state_dict'])
    return model,checkpoint


def verify_prior(output,device='cuda'):
    """Exact original-decoder equivalence plus cached-FP16 and full-backbone checks."""
    from .adapters import OriginalGazelle
    records=read_jsonl(PRIOR/'manifest.jsonl')
    record=records[0]; inputs=input_cache(record['cache_path'])
    index=int(np.flatnonzero(inputs['head_valid'])[0])
    original=OriginalGazelle(ROOT,device)
    cached=CachedOriginalGazelle(ROOT,device)
    image=load_images(record,inputs)[index]
    tensor=torch.from_numpy(image.transpose(2,0,1).copy()).float().to(device)[None]/255
    tensor=(tensor-tensor.new_tensor([.485,.456,.406])[None,:,None,None])/tensor.new_tensor([.229,.224,.225])[None,:,None,None]
    boxes=[[inputs['head_bbox'][index].tolist()]]
    # Historical v2 image features were generated with TF32 enabled; restore the
    # original training precision after this read-only numerical check.
    previous_tf32=torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32=True
    with torch.inference_mode():
        features=original.model.backbone(tensor)
        full=original.model(dict(images=tensor,bboxes=boxes))
        exact=cached.model(dict(images=features,bboxes=boxes))
        cached_features=torch.from_numpy(inputs['semantic'][index:index+1].astype(np.float32)).to(device)
        quantized=cached.model(dict(images=cached_features,bboxes=boxes))
    torch.backends.cuda.matmul.allow_tf32=previous_tf32
    decoder_error=float((full['heatmap'][0]-exact['heatmap'][0]).abs().max())
    fp16_error=float((full['heatmap'][0]-quantized['heatmap'][0]).abs().max())
    inout_error=float((full['inout'][0]-quantized['inout'][0]).abs().max())
    feature_error=float((features-cached_features).abs().max())
    passed=decoder_error<1e-6 and fp16_error<.01 and inout_error<.01
    result=dict(passed=passed,sample_id=record['sample_id'],camera=record['views'][index]['camera'],
        exact_original_forward_heatmap_max_abs=decoder_error,cached_fp16_heatmap_max_abs=fp16_error,
        cached_fp16_inout_max_abs=inout_error,cached_feature_max_abs=feature_error,
        cached_fp16_matches_original_dino=bool(torch.equal(features.half(),cached_features.half())),
        historical_dino_tf32=True,training_tf32_restored=bool(torch.backends.cuda.matmul.allow_tf32==previous_tf32),
        frozen_parameters=all(not p.requires_grad for p in original.model.parameters()) and all(not p.requires_grad for p in cached.model.parameters()),
        note='No decoder replacement: only identity backbone serves the unchanged original forward. FP16 cached features permitted at <0.01 heatmap/inout absolute error.')
    atomic_json(Path(output)/'prior_verification.json',result)
    if not passed: raise RuntimeError('Original GazeLLE equivalence failed: '+json.dumps(result))
    return result


def smoke(output,device='cuda',steps=200):
    comparison=establish(output)
    verification=verify_prior(output,device)
    records=[r for r in read_jsonl(PRIOR/'manifest.jsonl') if r['split']=='train'][:8]
    dataset=PriorDataset(records,comparison['gt_labels_path'])
    seed_everything(42); model,_=load_model(output,device)
    baseline=MultiViewXYZDecoder(**CONFIG['model']).to(device)
    baseline.load_state_dict(torch.load(BASE/'initial_state.pt',map_location='cpu',weights_only=True)['state_dict'])
    inputs,_,_=dataset.batch(np.arange(8),device)
    model.eval(); baseline.eval()
    with torch.no_grad():
        a,b=model(inputs),baseline(inputs)
        delta=float((a['gaze_xyz']-b['gaze_xyz']).abs().max())
        inout_delta=float((a['inout_logits']-b['inout_logits']).abs().max())
    if delta>1e-6 or inout_delta>1e-6: raise RuntimeError('Zero-prior initial model is not baseline-equivalent')
    del baseline,inputs
    optimizer=torch.optim.Adam(model.parameters(),lr=1e-4)
    with torch.no_grad(): before=run_epoch(model,dataset,np.arange(8))
    history=[]
    for step in range(1,steps+1):
        result=run_epoch(model,dataset,np.arange(8),optimizer)
        if step%20==0:
            history.append(dict(step=step,**result)); print(json.dumps(history[-1]),flush=True)
    with torch.no_grad(): after=run_epoch(model,dataset,np.arange(8))
    finite=all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    prior_grad=any(p.grad is not None and p.grad.abs().sum()>0 for p in model.prior_encoder.parameters())
    passed=bool(after['loss']<before['loss'] and finite and prior_grad)
    summary=dict(status='complete',passed=passed,before=before,after=after,steps=steps,history=history,
        baseline_xyz_initial_max_abs=delta,baseline_inout_initial_max_abs=inout_delta,
        gradients_finite=finite,prior_encoder_has_gradient=bool(prior_grad),prior_verification=verification,
        sample_ids=[r['sample_id'] for r in records],note='Training subset sanity check only; not a generalization result')
    atomic_json(Path(output)/'smoke.json',summary)
    if not passed: raise RuntimeError('GT prior smoke gate failed')
    return summary


def train(output,device='cuda'):
    output=Path(output)
    if not json.loads((output/'smoke.json').read_text())['passed']: raise RuntimeError('Successful smoke required')
    comparison=json.loads((output/'comparison.json').read_text())
    for path,key in [(output/'initial_state.pt','initial_state_sha256'),(PRIOR/'manifest.jsonl','paired_manifest_sha256'),
                     (Path(comparison['gt_labels_path']),'gt_labels_sha256')]:
        if file_hash(path)!=comparison[key]: raise RuntimeError('Locked experiment artifact changed')
    for name,digest in comparison['source_sha256'].items():
        if file_hash(ROOT/'src/cvgte'/name)!=digest: raise RuntimeError('Frozen source changed: '+name)
    seed_everything(42); model,_=load_model(output,device)
    records=read_jsonl(PRIOR/'manifest.jsonl')
    training=[r for r in records if r['split']=='train']; validation=[r for r in records if r['split']=='val']
    td=PriorDataset(training,comparison['gt_labels_path']); vd=PriorDataset(validation,comparison['gt_labels_path'])
    optimizer=torch.optim.Adam(model.parameters(),lr=1e-4)
    destination=output/'gt';destination.mkdir(exist_ok=True)
    if (destination/'history.json').exists(): raise RuntimeError('Refusing to overwrite an existing run')
    history=[];best=float('inf');bad=0;best_epoch=0;started=time.monotonic()
    for epoch in range(1,101):
        order=np.random.default_rng(42+epoch).permutation(len(training))
        train_stats=run_epoch(model,td,order,optimizer)
        with torch.no_grad(): val_stats=run_epoch(model,vd,np.arange(len(validation)))
        order_hash=hashlib.sha256('\n'.join(training[i]['sample_id'] for i in order).encode()).hexdigest()
        history.append(dict(epoch=epoch,train=train_stats,val=val_stats,order_sha256=order_hash,elapsed_seconds=time.monotonic()-started))
        print(json.dumps(history[-1]),flush=True)
        if val_stats['loss']<best:
            best,bad,best_epoch=val_stats['loss'],0,epoch
            checkpoint=dict(state_dict=model.state_dict(),model_arguments=CONFIG['model'],source='gt',epoch=epoch,
                val_loss=best,seed=42,initial_state_sha256=comparison['initial_state_sha256'],
                paired_manifest_sha256=comparison['paired_manifest_sha256'],config=CONFIG,coordinate_unit='raw_calibration_unit')
            torch.save(checkpoint,destination/'best.pt.tmp');os.replace(destination/'best.pt.tmp',destination/'best.pt')
        else: bad+=1
        atomic_json(destination/'history.json',history)
        atomic_json(destination/'run.json',dict(status='training',epochs_completed=epoch,best_epoch=best_epoch,
            best_validation_loss=best,elapsed_seconds=time.monotonic()-started))
        if bad>=10: break
    result=json.loads((destination/'run.json').read_text());result['status']='complete';atomic_json(destination/'run.json',result)
    return result


def evaluate(output,device='cuda'):
    output=Path(output);comparison=json.loads((output/'comparison.json').read_text())
    if file_hash(PRIOR/'manifest.jsonl')!=comparison['paired_manifest_sha256']: raise RuntimeError('Evaluation manifest changed')
    prep=json.loads((BASE/'prepare_summary.json').read_text())
    records=[r for r in read_jsonl(PRIOR/'manifest.jsonl') if r['split']=='test']
    gt2={r['sample_id']:r for r in read_jsonl(comparison['gt_labels_path']) if r['split']=='test'}
    gt3={r['sample_id']:r for r in read_jsonl(prep['evaluation_labels_path'])}
    dataset=PriorDataset(records);model,checkpoint=load_model(output,device,True);model.eval();predictions=[]
    with torch.no_grad():
        for offset in range(0,len(records),8):
            group=list(range(offset,min(offset+8,len(records))));inputs,_,ids=dataset.batch(group,device)
            result=model(inputs);xyz=result['gaze_xyz'].cpu().numpy()
            uv=normalized_projection(result['gaze_xyz'],inputs,epsilon=1e-8,positive_only=False)[0].cpu().numpy()
            probabilities=result['inout_probability'].cpu().numpy()
            if not np.isfinite(xyz).all() or not np.isfinite(uv).all() or not np.isfinite(probabilities).all(): raise RuntimeError('Nonfinite test output')
            for j,index in enumerate(group):
                record=records[index];sid=ids[j];label=gt2[sid]
                target=valid_point(gt3.get(sid,{}).get('target_3d',{}));eye=valid_point(gt3.get(sid,{}).get('eye_3d',{}));angle=None
                if target is not None and eye is not None:
                    a,b=xyz[j]-eye,target-eye
                    if np.linalg.norm(a)>1e-10 and np.linalg.norm(b)>1e-10:
                        angle=float(np.degrees(np.arccos(np.clip(a@b/np.linalg.norm(a)/np.linalg.norm(b),-1,1))))
                views=[]
                for c,camera in enumerate(label['cameras']):
                    valid=bool(label['location_valid'][c]);rt=inputs['RT'][j,c].cpu().numpy();z=float(rt[2,:3]@xyz[j]+rt[2,3])
                    views.append(dict(camera=camera,predicted_uv=uv[j,c].tolist(),predicted_camera_z=z,predicted_in_front=z>0,
                        projected_finite=True,gt_uv=label['uv'][c] if valid else None,distance_2d_valid=valid,
                        distance_2d=float(np.linalg.norm(uv[j,c]-label['uv'][c])) if valid else None,
                        inout_probability=float(probabilities[j,c]),inout_gt=label['inout'][c],inout_valid=label['inout_valid'][c],
                        head_visible=bool(inputs['head_valid'][j,c])))
                predictions.append(dict(sample_id=sid,scene=record['scene'],source='gt',gaze_xyz=xyz[j].tolist(),
                    coordinate_unit='raw_calibration_unit',target_gt_xyz=target.tolist() if target is not None else None,
                    target_gt_valid=target is not None,distance_3d=float(np.linalg.norm(xyz[j]-target)) if target is not None else None,
                    angle_degrees=angle,views=views))
    destination=output/'evaluation';destination.mkdir(exist_ok=True)
    with (destination/'predictions_gt.jsonl').open('w') as handle:
        for row in predictions: handle.write(json.dumps(row,allow_nan=False)+'\n')
    baseline=read_jsonl(BASE/'evaluation/predictions_gt.jsonl')
    if {r['sample_id'] for r in baseline}!={r['sample_id'] for r in predictions}: raise RuntimeError('Baseline test samples differ')
    metrics=dict(test_scene='Kitchen',test_input_samples=len(records),prediction_failures=[],coordinate_unit='raw_calibration_unit',
        gt_2d_supervised=metrics_for(predictions,'raw_calibration_unit'),baseline_gt_2d_supervised=metrics_for(baseline,'raw_calibration_unit'),
        trained_checkpoint=dict(epoch=checkpoint['epoch'],val_loss=checkpoint['val_loss']),
        scope_note='Frozen original GazeLLE input prior; true 2D GT only; otherwise unchanged direct XYZ. Single Kitchen holdout.')
    atomic_json(destination/'metrics.json',metrics)
    comparisons=[dict(model='direct_xyz_gt',**metrics_for(baseline,'raw_calibration_unit')),
                 dict(model='direct_xyz_gazelle_prior_gt',**metrics_for(predictions,'raw_calibration_unit'))]
    for version in ('v1','v2'):
        old=read_jsonl(ROOT/('outputs/compare_full_'+version+'/evaluation/predictions_gt.jsonl'))
        ids={r['sample_id'] for r in predictions};matched=[r for r in old if r['sample_id'] in ids]
        comparisons.append(dict(model='ray_'+version+'_gt',**metrics_for(matched,'raw_calibration_unit')))
    atomic_json(destination/'comparison.json',dict(rows=comparisons,note='Only direct XYZ baseline vs prior isolates prior addition; ray comparisons change full strategy.'))
    from .xyz_prior_visualization import render_results
    render_results(records,baseline,predictions,output)
    return metrics


def main():
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=('prepare','smoke','train','evaluate'))
    parser.add_argument('--output',type=Path,default=OUTPUT);args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    result=prepare_prior(ROOT,PRIOR) if args.command=='prepare' else globals()[args.command](args.output)
    print(json.dumps(result),flush=True)

if __name__=='__main__': main()
