"""Paired pseudo/GT3D baselines; full coverage and validation-only selection."""
import argparse
import fcntl
import hashlib
import json
import math
import os
import random
import time
import traceback
from pathlib import Path
import numpy as np
import torch
from cvgte.evaluation import average_precision
from .common import ROOT,OUT,MANIFEST,COUNTS,TOTAL,atomic,read_json,digest,now,extraction_signature
from .data import Dataset,queries
from .model import Decoder,decode,loss,targets,DECODE_MODES

MODES=('pseudo','gt3d')
POLICY=dict(optimizer='Adam',learning_rate=1e-4,batch_size=8,max_epochs=100,patience=10,
            selection='validation_global_mean_distance_3d_cm',tie='keep_earliest',
            paired_initialization=True,paired_order=True,paired_jitter=True,jitter='train_only',
            gt3d_sigma_scene_fraction=.05,kl_weight=10.,teacher_inout_bce_weight=1.,
            additional_losses=[],default_decode='global_mean',local_mean_radius_scene_fraction=.02,
            target_role='supervision_and_evaluation_only',eye='device_position_proxy',
            geometric_inout='target_projects_in_front_and_inside_image; no_manual_occlusion_label')

def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)

def state_hash(model):
    h=hashlib.sha256()
    for key,value in model.state_dict().items():
        h.update(key.encode());h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def save_checkpoint(path,value):
    path=Path(path);tmp=path.with_name(path.name+'.tmp.'+str(os.getpid()))
    torch.save(value,tmp);tmp.replace(path)

def run_dir(mode,seed):return OUT/'runs'/mode/f'seed{seed}'

def training_gate():
    protocol=OUT/'protocol.json';prepared=OUT/'full_prepared.json';preflight=OUT/'preflight.json'
    p=read_json(prepared);c=read_json(preflight)
    if p.get('status')!='complete' or p.get('total')!=TOTAL or p.get('ready')!=TOTAL or p.get('failed') not in (0,[],None):
        raise RuntimeError('full_input_coverage_not_ready')
    sig=extraction_signature()
    if p.get('extraction_signature')!=sig or c.get('extraction_signature')!=sig:
        raise RuntimeError('preparation_or_preflight_source_signature_changed')
    if c.get('status')!='passed' or c.get('protocol_sha256')!=digest(protocol):
        raise RuntimeError('valid_preflight_required')
    return dict(protocol_sha256=digest(protocol),full_prepared_sha256=digest(prepared),
                preflight_sha256=digest(preflight),extraction_signature=sig)

def code_hashes():
    from experiments.selfmvgte_reproduce_v1 import gat_loso_objective
    import cvgte.model
    paths=[Path(__file__),Path(__file__).with_name('model.py'),Path(__file__).with_name('data.py'),
           Path(gat_loso_objective.__file__),Path(cvgte.model.__file__)]
    return {str(path.relative_to(ROOT)):digest(path) for path in paths}

def angle_degrees(a,b):
    na=torch.linalg.vector_norm(a,dim=-1);nb=torch.linalg.vector_norm(b,dim=-1)
    good=(na>1e-8)&(nb>1e-8)&torch.isfinite(a).all(-1)&torch.isfinite(b).all(-1)
    cosine=(a*b).sum(-1)/(na*nb).clamp_min(1e-12)
    return torch.rad2deg(torch.acos(cosine.clamp(-1,1))),good

def stats(values):
    if not values:return dict(n=0,mean=None,median=None)
    a=np.asarray(values,dtype=np.float64)
    if not np.isfinite(a).all():raise RuntimeError('nonfinite_evaluation_values')
    return dict(n=len(values),mean=float(a.mean()),median=float(np.median(a)))

def run_epoch(model,data,order,optimizer=None,progress_path=None,phase='',number=0,prediction_path=None):
    started=time.monotonic();order=np.asarray(order,dtype=np.int64)
    if not np.array_equal(np.sort(order),np.arange(len(data))):raise ValueError('epoch_must_cover_every_sample_once')
    model.train(optimizer is not None);device=next(model.parameters()).device
    sums=dict(kl=0.,bce=0.,spatial=0,views=0,samples=0,supervised_samples=0,zero_supervision_batches=0)
    modes=DECODE_MODES if prediction_path else ('global_mean',)
    measured={name:dict(d3=[],d2=[],angle=[],initial=[],truth=[],scores=[]) for name in modes}
    out=None;tmp=None
    if prediction_path:
        prediction_path=Path(prediction_path);prediction_path.parent.mkdir(parents=True,exist_ok=True)
        tmp=prediction_path.with_name(prediction_path.name+'.tmp.'+str(os.getpid()));out=tmp.open('w')
    try:
        for offset in range(0,len(order),POLICY['batch_size']):
            x,y,ids=data.batch(order[offset:offset+POLICY['batch_size']],device=device)
            with torch.set_grad_enabled(optimizer is not None):
                pred=model(x);value,detail=loss(pred,x,y,data.mode)
                if not torch.isfinite(value):raise RuntimeError('nonfinite_loss:'+','.join(ids))
                if optimizer is not None:
                    optimizer.zero_grad(set_to_none=True)
                    if detail['supervised_samples']:
                        value.backward()
                        if any(v.grad is not None and not torch.isfinite(v.grad).all() for v in model.parameters()):
                            raise RuntimeError('nonfinite_gradient:'+','.join(ids))
                        optimizer.step()
                    else:sums['zero_supervision_batches']+=1
            sums['kl']+=detail['kl']*detail['spatial_samples'];sums['bce']+=detail['inout_bce']*detail['inout_views']
            sums['spatial']+=detail['spatial_samples'];sums['views']+=detail['inout_views'];sums['samples']+=len(ids)
            sums['supervised_samples']+=detail['supervised_samples']
            if optimizer is None:
                m3=y['target_valid'].bool();m2=y['location_valid'].bool();mi=y['inout_valid'].bool()
                target=y['target_xyz'].double();eye=x['eye_xyz_m'].double();reference=target-eye
                initial,initial_good=angle_degrees(x['direction_world'].double(),reference)
                per_sample=[dict(sample_id=sid,status='predicted',target_xyz_m=target[i].tolist(),
                                 eye_proxy_xyz_m=eye[i].tolist(),initial_angle_degrees=float(initial[i]) if initial_good[i] else None,
                                 decodes={}) for i,sid in enumerate(ids)] if out else None
                for name in modes:
                    dec=decode(pred,x,name);points=dec['gaze_xyz_m'].double()
                    e3=torch.linalg.vector_norm(points-target,dim=-1)*100
                    e2=torch.linalg.vector_norm(dec['reprojected_uv'].double()-y['uv'].double(),dim=-1)
                    angular,angular_good=angle_degrees(points-eye,reference)
                    row=measured[name]
                    row['d3'].extend(e3[m3].cpu().tolist());row['d2'].extend(e2[m2].cpu().tolist())
                    row['angle'].extend(angular[m3&angular_good].cpu().tolist());row['initial'].extend(initial[m3&initial_good].cpu().tolist())
                    row['truth'].extend(y['inout'][mi].cpu().tolist());row['scores'].extend(dec['inout_probability'][mi].cpu().tolist())
                    if out:
                        for i in range(len(ids)):
                            per_sample[i]['decodes'][name]=dict(gaze_xyz_m=points[i].cpu().tolist(),distance_3d_cm=float(e3[i]) if m3[i] else None,
                                angle_degrees=float(angular[i]) if m3[i]&angular_good[i] else None,
                                reprojected_uv=dec['reprojected_uv'][i].cpu().tolist(),inout_probability=dec['inout_probability'][i].cpu().tolist(),
                                distance_2d_normalized=[float(e2[i,j]) if m2[i,j] else None for j in range(5)])
                if out:
                    for row in per_sample:out.write(json.dumps(row,allow_nan=False)+'\n')
            if progress_path and (offset==0 or (offset//POLICY['batch_size']+1)%100==0 or sums['samples']==len(order)):
                progress=dict(status='running',phase=phase,epoch=number,samples=sums['samples'],total=len(order),
                              seconds=time.monotonic()-started,batch_loss=float(value.detach()),updated_utc=now())
                atomic(progress_path,progress);print('PROGRESS',data.mode,json.dumps(progress),flush=True)
        if sums['samples']!=len(data):raise RuntimeError('incomplete_epoch_coverage')
        kl=sums['kl']/max(1,sums['spatial']);bce=sums['bce']/max(1,sums['views'])
        result=dict(loss=10*kl+bce,kl=kl,inout_bce=bce,samples=sums['samples'],spatial_samples=sums['spatial'],
                    inout_views=sums['views'],supervised_samples=sums['supervised_samples'],
                    zero_supervision_batches=sums['zero_supervision_batches'],seconds=time.monotonic()-started,
                    input_samples=len(data),input_failures=0)
        if optimizer is None:
            summaries={}
            for name,row in measured.items():
                summaries[name]=dict(distance_3d_cm=stats(row['d3']),distance_2d_normalized=stats(row['d2']),
                    angle_degrees=stats(row['angle']),initial_angle_degrees=stats(row['initial']),
                    inout_ap=float(average_precision(row['truth'],row['scores'])) if row['truth'] else None,
                    inout_views=len(row['truth']))
            g=summaries['global_mean']
            result.update(decodes=summaries,distance_3d_cm=g['distance_3d_cm']['mean'],
                          distance_2d_normalized=g['distance_2d_normalized']['mean'],inout_ap=g['inout_ap'],
                          angle_degrees=g['angle_degrees']['mean'],initial_angle_degrees=g['initial_angle_degrees']['mean'],
                          localization_metric_samples=g['distance_3d_cm']['n'])
        if out:
            out.flush();out.close();out=None;tmp.replace(prediction_path)
        return result
    finally:
        if out:out.close()

def smoke(device='cuda',seed=42):
    """Small train-only pilot check; restores caller RNG and writes no checkpoints."""
    from .inputs import pilot_rows
    saved=dict(python=random.getstate(),numpy=np.random.get_state(),cpu=torch.get_rng_state(),
               cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
    try:
        rows=[r for r in pilot_rows() if r['split']=='train'][:2]
        if not rows:raise RuntimeError('pilot_requires_train_rows')
        results={};initial_hash=None;query_hash=None
        for mode in MODES:
            seed_all(seed);model=Decoder(5).to(device);h=state_hash(model)
            if initial_hash is None:initial_hash=h
            if h!=initial_hash:raise RuntimeError('unpaired_initialization')
            data=Dataset('train',mode,seed,rows=rows);data.epoch=1;data.jitter=True
            x,y,ids=data.batch(np.arange(len(rows)),device=device)
            qh=hashlib.sha256(x['query_xyz_m'].cpu().numpy().tobytes()).hexdigest()
            if query_hash is None:query_hash=qh
            if qh!=query_hash:raise RuntimeError('unpaired_jitter')
            if any(k in x for k in ('target_xyz','target_valid','gaze_gt')):raise RuntimeError('target_leak_in_input')
            pred=model(x);value,detail=loss(pred,x,y,mode);q,good=targets(pred,x,y,mode)
            if not torch.isfinite(value) or not torch.isfinite(q).all() or not torch.allclose(q[good].sum(-1),torch.ones_like(q[good].sum(-1)),atol=1e-5):
                raise RuntimeError('invalid_smoke_loss_or_distribution')
            if not detail['supervised_samples']:raise RuntimeError('smoke_has_no_supervision')
            value.backward()
            if not all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()):raise RuntimeError('nonfinite_smoke_gradient')
            if (pred['valid']&~x['view_available'].bool()[...,None]).any():raise RuntimeError('missing_view_leaks_into_candidates')
            decodes={}
            for name in DECODE_MODES:
                dec=decode(pred,x,name)
                if not all(torch.isfinite(v).all() for v in dec.values()):raise RuntimeError('nonfinite_smoke_decode')
                decodes[name]=dict(mean_3d_cm=float((100*torch.linalg.vector_norm(dec['gaze_xyz_m']-y['target_xyz'],dim=-1)).mean()))
            results[mode]=dict(loss=float(value.detach()),detail=detail,decodes=decodes,sample_ids=ids,
                               available_views=x['view_available'].sum(-1).cpu().tolist())
        return dict(status='passed',initial_state_sha256=initial_hash,query_sha256=query_hash,
                    trainable_parameters=sum(p.numel() for p in model.parameters()),groups=results,
                    test_labels_used=False,caller_rng_restored=True)
    finally:
        random.setstate(saved['python']);np.random.set_state(saved['numpy']);torch.set_rng_state(saved['cpu'])
        if saved['cuda'] is not None:torch.cuda.set_rng_state_all(saved['cuda'])

def task(mode,seed=42):
    if mode not in MODES or seed!=42:raise ValueError('authorized_modes_pseudo_gt3d_seed42_only')
    if not torch.cuda.is_available():raise RuntimeError('training_requires_allocated_cuda')
    gate=training_gate();d=run_dir(mode,seed);d.mkdir(parents=True,exist_ok=True)
    seed_all(seed);model=Decoder(5);initial_hash=state_hash(model);model=model.cuda()
    optimizer=torch.optim.Adam(model.parameters(),lr=POLICY['learning_rate'])
    config=dict(mode=mode,seed=seed,policy=POLICY,initial_state_sha256=initial_hash,**gate,code_sha256=code_hashes(),
                trainable_parameters=sum(p.numel() for p in model.parameters()),counts=COUNTS,
                label_manifest_sha256={split:digest(MANIFEST/(split+'.jsonl')) for split in COUNTS})
    config_hash=hashlib.sha256(json.dumps(config,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    if (d/'config.json').exists() and read_json(d/'config.json')!=config:raise RuntimeError('resume_configuration_changed')
    atomic(d/'config.json',config)
    if (d/'evaluation.json').exists():
        prior=read_json(d/'evaluation.json')
        if prior.get('status')=='complete' and prior.get('config_sha256')==config_hash:return prior
    td=Dataset('train',mode,seed);vd=Dataset('val',mode,seed)
    if len(td)!=COUNTS['train'] or len(vd)!=COUNTS['val']:raise RuntimeError('official_train_val_count_mismatch')
    history=[];best3=bestloss=math.inf;bad=0;first=1;elapsed=0.
    if (d/'last.pt').exists():
        ck=torch.load(d/'last.pt',map_location='cpu',weights_only=False)
        if ck['config_sha256']!=config_hash or ck['config']!=config:raise RuntimeError('checkpoint_configuration_changed')
        model.load_state_dict(ck['state_dict']);optimizer.load_state_dict(ck['optimizer'])
        history=ck['history'];first=ck['epoch']+1;best3=ck['best3'];bestloss=ck['bestloss'];bad=ck['bad']
        torch.set_rng_state(ck['cpu_rng']);torch.cuda.set_rng_state_all(ck['cuda_rng']);np.random.set_state(ck['numpy_rng']);random.setstate(ck['python_rng'])
        elapsed=history[-1]['seconds'];del ck
    else:
        initial=run_epoch(model,vd,np.arange(len(vd)),progress_path=d/'progress.json',phase='initial_validation')
        atomic(d/'initial_validation.json',dict(metrics=initial,config_sha256=config_hash))
    started=time.monotonic()
    for epoch in range(first,POLICY['max_epochs']+1):
        if bad>=POLICY['patience']:break
        td.epoch=epoch;td.jitter=True
        order=np.random.default_rng(seed+epoch).permutation(len(td))
        train=run_epoch(model,td,order,optimizer,d/'progress.json','train',epoch)
        val=run_epoch(model,vd,np.arange(len(vd)),None,d/'progress.json','validation',epoch)
        if not math.isfinite(val['distance_3d_cm']) or not math.isfinite(val['loss']):raise RuntimeError('invalid_validation_metric')
        improved=val['distance_3d_cm']<best3;improved_loss=val['loss']<bestloss
        best3=min(best3,val['distance_3d_cm']);bestloss=min(bestloss,val['loss']);bad=0 if improved else bad+1
        order_hash=hashlib.sha256('\n'.join(td.rows[int(i)]['sample_id'] for i in order).encode()).hexdigest()
        entry=dict(epoch=epoch,train=train,val=val,train_seconds=train['seconds'],val_seconds=val['seconds'],
                   seconds=elapsed+time.monotonic()-started,patience_used=bad,improved_3d=improved,order_sha256=order_hash,
                   config_sha256=config_hash,completed_utc=now())
        history.append(entry)
        ck=dict(config=config,config_sha256=config_hash,epoch=epoch,state_dict=model.state_dict(),val=val)
        if improved:save_checkpoint(d/'best_3d.pt',ck)
        if improved_loss:save_checkpoint(d/'best_loss.pt',ck)
        save_checkpoint(d/'last.pt',dict(ck,optimizer=optimizer.state_dict(),history=history,best3=best3,bestloss=bestloss,bad=bad,
            cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),numpy_rng=np.random.get_state(),python_rng=random.getstate()))
        atomic(d/'history.json',history)
        atomic(d/'run.json',dict(status='training',epoch=epoch,best_validation_3d_cm=best3,bad_epochs=bad,
                                seconds=entry['seconds'],config_sha256=config_hash,updated_utc=now()))
        print('EPOCH',mode,seed,json.dumps(entry,allow_nan=False),flush=True)
    if not history:raise RuntimeError('training_finished_without_epoch')
    selection={name:min(history,key=lambda e:e['val'][metric])['epoch'] for name,metric in [('best_3d','distance_3d_cm'),('best_loss','loss')]}
    frozen=dict(status='complete',selection=selection,config_sha256=config_hash,epochs=len(history),
                stop_reason='patience_3d' if bad>=POLICY['patience'] else 'max_epochs',completed_utc=now(),
                checkpoints={name:digest(d/(name+'.pt')) for name in selection})
    atomic(d/'training_complete.json',frozen)
    test=Dataset('test',mode,seed,evaluation=True)
    if len(test)!=COUNTS['test']:raise RuntimeError('official_test_count_mismatch')
    results={};by_epoch={}
    for name,epoch in selection.items():
        ck=torch.load(d/(name+'.pt'),map_location='cpu',weights_only=False)
        if ck['epoch']!=epoch or ck['config_sha256']!=config_hash:raise RuntimeError('selected_checkpoint_mismatch')
        out=d/'evaluation'/name;out.mkdir(parents=True,exist_ok=True)
        if epoch in by_epoch:
            other=by_epoch[epoch];result=results[other]['test'];prediction_path=d/'evaluation'/other/'predictions.jsonl'
            record=dict(status='complete',selection=name,epoch=epoch,test=result,validation=ck['val'],
                        config_sha256=config_hash,predictions=str(prediction_path),reused_identical_epoch=other,completed_utc=now())
        else:
            model.load_state_dict(ck['state_dict']);prediction_path=out/'predictions.jsonl'
            result=run_epoch(model,test,np.arange(len(test)),None,d/'progress.json','test_'+name,epoch,prediction_path)
            if result['samples']!=COUNTS['test'] or result['localization_metric_samples']!=COUNTS['test']:raise RuntimeError('incomplete_test_coverage')
            record=dict(status='complete',selection=name,epoch=epoch,test=result,validation=ck['val'],config_sha256=config_hash,
                        predictions=str(prediction_path),predictions_sha256=digest(prediction_path),completed_utc=now())
            by_epoch[epoch]=name
        atomic(out/'metrics.json',record);results[name]=record
    summary=dict(status='complete',mode=mode,seed=seed,default_checkpoint='best_3d',default_decode='global_mean',
                 config_sha256=config_hash,training=frozen,checkpoints=results,completed_utc=now())
    atomic(d/'evaluation.json',summary)
    atomic(d/'run.json',dict(status='complete',epoch=history[-1]['epoch'],best_validation_3d_cm=best3,
                            config_sha256=config_hash,stop_reason=frozen['stop_reason'],completed_utc=now()))
    print('COMPLETE',mode,seed,json.dumps({k:v['test']['distance_3d_cm'] for k,v in results.items()}),flush=True)
    return summary

def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['task','smoke']);p.add_argument('--mode',choices=MODES)
    p.add_argument('--seed',type=int,default=42);p.add_argument('--device',default='cuda');a=p.parse_args();torch.set_num_threads(2)
    if a.stage=='smoke':print(json.dumps(smoke(a.device,a.seed),indent=2,allow_nan=False));return
    if not a.mode:p.error('--mode is required for task')
    d=run_dir(a.mode,a.seed);d.mkdir(parents=True,exist_ok=True)
    with (d/'task.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:task(a.mode,a.seed)
        except Exception as exc:
            atomic(d/'failure.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),failed_utc=now()))
            raise
if __name__=='__main__':main()
