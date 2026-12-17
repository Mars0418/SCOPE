"""C0400 mixed 80/10/10, checkpoint and early stop selected by validation 3D."""
import argparse
import fcntl
import hashlib
import json
import random
import time
import numpy as np
import torch
from torch.nn import functional as F
from cvgte import factorial_inputs as fi,factorial_train as ft
from cvgte import direction_swap_experiment as ds,semantic_study as ss,w_series as w1
from cvgte.w6_supervision import target_3d
from cvgte.training import atomic_json,read_jsonl,file_hash,seed_everything
from cvgte.uniform_decode import decode_prediction
from cvgte.evaluation import metrics_for,average_precision
from . import inputs as inp
from . import selection
from experiments.gaze_visibility_count_v1.model import InteractionScorer

OUT=inp.OUT
FOLDS=inp.FOLDS
VARIANTS=inp.VARIANTS
Dataset=inp.Dataset
supervision_labels=inp.supervision_labels
label_arrays=ft.label_arrays


def run_dir(fold,variant,seed):return OUT/fold/f'seed{seed}'/variant


def build_model(variant,seed):
    spec=VARIANTS[variant]
    args=dict(rounds=spec['rounds'],occlusion=spec['occlusion'],semantic_dim=1152,dimension=128,heads=4,gate_gamma=10.,absolute=spec['absolute'],cone=spec['cone'])
    seed_everything(seed);model=InteractionScorer(**args)
    return model,args,f'fresh W7-compatible backbone and identical interaction initialization seed {seed}'


@torch.no_grad()
def targets(labels,cache):
    return target_3d(cache['query_xyz_m'],cache['query_mask'],labels['target_xyz'],
        labels['common_localization'].bool()&labels['target_valid'].bool(),cache['scene_scale_m'],.05)


def loss(prediction,labels,cache,direction_weight):
    q,good=targets(labels,cache)
    each=(q*(q.clamp_min(1e-30).log()-prediction['log_probabilities'])).sum(-1)
    zero=prediction['log_probabilities'].sum()*0.
    kl=each[good].mean() if good.any() else zero
    gt=F.normalize(labels['target_xyz']-cache['eye_xyz'],dim=-1,eps=1e-8)
    directional=1-(prediction['auxiliary_direction']*gt).sum(-1).clamp(-1,1)
    direction=directional[good].mean() if good.any() else zero
    mask=labels['inout_valid'].bool()
    bce=F.binary_cross_entropy(prediction['inout_probability'][mask].clamp(1e-6,1-1e-6),
        labels['inout'][mask].float()) if mask.any() else zero
    return 10*kl+bce+direction_weight*direction,dict(kl=kl.detach(),direction=direction.detach(),
        inout_bce=bce.detach(),spatial_samples=int(good.sum()),inout_views=int(mask.sum()),
        supervised_samples=int((good|mask.any(-1)).sum()))


def run_epoch(model, data, order, optimizer=None):
    model.train(optimizer is not None)
    totals = dict(kl_sum=0., bce_sum=0., direction_sum=0., spatial_samples=0, inout_views=0, supervised_samples=0, samples=0, skipped_batches=0)
    distances3,distances2,inlabels,inscores=[],[],[],[]
    for start in range(0, len(order), 8):
        indices = order[start:start+8]
        x, y, _ = data.batch(indices, 'cuda')
        with torch.set_grad_enabled(optimizer is not None):
            p = model(x)
            value, detail = loss(p, y, x, data.spec['direction_weight'])
            if not torch.isfinite(value):
                raise RuntimeError('Nonfinite factorial loss')
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                if detail['supervised_samples']:
                    value.backward()
                    if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                        raise RuntimeError('Nonfinite factorial gradient')
                    optimizer.step()
                else:
                    totals['skipped_batches'] += 1
        if optimizer is None:
            with torch.no_grad():
                m3=y['target_valid'].bool()
                distances3.extend(torch.linalg.vector_norm(p['gaze_xyz_m']-y['target_xyz'],dim=-1)[m3].cpu().tolist())
                m2=y['location_valid'].bool()
                distances2.extend(torch.linalg.vector_norm(p['reprojected_uv']-y['uv'],dim=-1)[m2].cpu().tolist())
                mi=y['inout_valid'].bool()
                inlabels.extend(y['inout'][mi].cpu().tolist());inscores.extend(p['inout_probability'][mi].cpu().tolist())
        totals['direction_sum'] += float(detail['direction'])*detail['spatial_samples']
        totals['kl_sum'] += float(detail['kl'])*detail['spatial_samples']
        totals['bce_sum'] += float(detail['inout_bce'])*detail['inout_views']
        for k in ['spatial_samples','inout_views','supervised_samples']:
            totals[k] += detail[k]
        totals['samples'] += len(indices)
    totals['kl'] = totals.pop('kl_sum')/max(1,totals['spatial_samples'])
    totals['inout_bce'] = totals.pop('bce_sum')/max(1,totals['inout_views'])
    totals['direction'] = totals.pop('direction_sum')/max(1,totals['spatial_samples'])
    totals['loss'] = 10*totals['kl']+totals['inout_bce']+data.spec['direction_weight']*totals['direction']
    totals['input_samples'] = len(data.rows)
    totals['input_abstentions'] = len(data.rows)-len(order)
    if optimizer is None:
        totals.update(distance_3d_cm=float(np.mean(distances3)) if distances3 else None,
            distance_2d_normalized=float(np.mean(distances2)) if distances2 else None,
            inout_ap=average_precision(inlabels,inscores),localization_metric_samples=len(distances3))
    return totals

def train(fold, variant, seed):
    inp.verify(fold)
    pre = json.loads((OUT/'preflight.json').read_text())
    assert pre['status']=='passed' and pre['protocol_sha256']==file_hash(OUT/'protocol.json')
    d = run_dir(fold,variant,seed); d.mkdir(parents=True,exist_ok=True)
    if (d/'run.json').exists() and json.loads((d/'run.json').read_text())['status']=='complete':
        return
    spec = VARIANTS[variant];rows=inp.rows()
    tr=[r for r in rows if r['split']=='train'];va=[r for r in rows if r['split']=='val']
    td=Dataset(tr,fold,variant,supervision_labels(fold,tr));vd=Dataset(va,fold,variant,supervision_labels(fold,va))
    ti,vi=td.usable_indices(),vd.usable_indices();assert len(ti) and len(vi)
    model,args,source=build_model(variant,seed);ih=w1.state_hash(model)
    seed_everything(seed);model=model.cuda()
    optimizer=torch.optim.Adam(model.parameters(),lr=1e-4)
    ph=file_hash(OUT/'protocol.json')
    atomic_json(d/'config.json',dict(fold=fold,variant=variant,seed=seed,factors=spec,policy=inp.POLICY,
        initial_state_sha256=ih,model_arguments=args,init=source,protocol_sha256=ph,
        prepared_sha256=file_hash(inp.PREPARED)))
    first=1;best=float('inf');best_loss=float('inf');bad=0;history=[];start=time.time()
    if (d/'last.pt').exists():
        c=torch.load(d/'last.pt',map_location='cpu',weights_only=False)
        assert c['initial_state_sha256']==ih and c['protocol_sha256']==ph and c['seed']==seed and c['variant']==variant
        model.load_state_dict(c['state_dict']);optimizer.load_state_dict(c['optimizer'])
        assert c['checkpoint_metric']==selection.METRIC
        first=c['epoch']+1;best=c['best_3d'];best_loss=c['best_loss'];bad=c['bad'];history=c['history']
        torch.set_rng_state(c['rng_cpu']);torch.cuda.set_rng_state_all(c['rng_cuda'])
        np.random.set_state(c['rng_numpy']);random.setstate(c['rng_python'])
    if first==1:
        with torch.no_grad():initial=run_epoch(model,vd,vi)
        atomic_json(d/'initial_validation.json',dict(epoch=0,val=initial))
    for epoch in range(first,101):
        if bad>=10:break
        full=np.random.default_rng(seed+epoch).permutation(len(tr))
        order=full[np.isin(full,ti)]
        torch.cuda.synchronize();epoch_start=time.perf_counter()
        training=run_epoch(model,td,order,optimizer)
        torch.cuda.synchronize();train_seconds=time.perf_counter()-epoch_start;val_start=time.perf_counter()
        with torch.no_grad():validation=run_epoch(model,vd,vi)
        torch.cuda.synchronize();val_seconds=time.perf_counter()-val_start
        assert np.isfinite(training['loss']) and np.isfinite(validation['loss'])
        decision=selection.advance(validation,best,bad)
        entry=dict(epoch=epoch,train=training,val=validation,seconds=time.time()-start,train_seconds=train_seconds,val_seconds=val_seconds,
            full_order_sha256=hashlib.sha256('\n'.join(tr[i]['sample_id'] for i in full).encode()).hexdigest())
        history.append(entry);print('MIX400_3D_EPOCH',fold,variant,seed,json.dumps(entry),flush=True)
        info=dict(state_dict=model.state_dict(),model_arguments=args,fold=fold,variant=variant,seed=seed,
            epoch=epoch,val_loss=validation['loss'],val_distance_3d_cm=decision['value'],
            checkpoint_metric=selection.METRIC,initial_state_sha256=ih,protocol_sha256=ph)
        best,bad=decision['best'],decision['bad']
        if decision['improved']:
            torch.save(info,d/'best_3d.pt.tmp');(d/'best_3d.pt.tmp').replace(d/'best_3d.pt')
        if validation['loss']<best_loss:
            best_loss=validation['loss']
            torch.save(info,d/'best_loss.pt.tmp');(d/'best_loss.pt.tmp').replace(d/'best_loss.pt')
        torch.save(dict(info,optimizer=optimizer.state_dict(),best_3d=best,best_loss=best_loss,bad=bad,history=history,
            rng_cpu=torch.get_rng_state(),rng_cuda=torch.cuda.get_rng_state_all(),
            rng_numpy=np.random.get_state(),rng_python=random.getstate()),d/'last.pt.tmp')
        (d/'last.pt.tmp').replace(d/'last.pt');atomic_json(d/'history.json',history)
        atomic_json(d/'run.json',dict(status='training',fold=fold,variant=variant,seed=seed,epoch=epoch,
            best_validation_3d_cm=best,best_validation_loss=best_loss,checkpoint_metric=selection.METRIC,bad_epochs=bad,initial_state_sha256=ih,protocol_sha256=ph,
            training_samples=len(ti),validation_samples=len(vi),seconds=time.time()-start))
    assert history
    status=json.loads((d/'run.json').read_text());status['status']='complete';atomic_json(d/'run.json',status)
    del model,optimizer;torch.cuda.empty_cache()

def evaluate(fold, variant, seed):
    inp.verify(fold);d=run_dir(fold,variant,seed);out=d/'evaluation';out.mkdir(parents=True,exist_ok=True)
    assert json.loads((d/'run.json').read_text())['status']=='complete'
    c=torch.load(d/'best_3d.pt',map_location='cpu',weights_only=True)
    assert c['checkpoint_metric']==selection.METRIC
    history=json.loads((d/'history.json').read_text())
    expected=min(history,key=lambda h:h['val']['distance_3d_cm'])
    assert c['epoch']==expected['epoch'] and c['val_distance_3d_cm']==expected['val']['distance_3d_cm']
    assert c['protocol_sha256']==file_hash(OUT/'protocol.json')
    model,_,_=build_model(variant,seed);assert w1.state_hash(model)==c['initial_state_sha256']
    model.load_state_dict(c['state_dict']);model=model.cuda().eval()
    rows=[r for r in inp.rows() if r['split']=='test'];data=Dataset(rows,fold,variant)
    active=data.usable_indices();active_set=set(active.tolist())
    labels2=ds.train_labels();labels3={r['sample_id']:r for r in read_jsonl(ds.V2/'evaluation_only.jsonl')}
    predictions={m:{} for m in ['global_mean','argmax','local_mean']};diagnostics=[]
    probdir=out/'probabilities';probdir.mkdir(exist_ok=True)
    with torch.no_grad():
        for start in range(0,len(active),8):
            idx=active[start:start+8];x,_,_=data.batch(idx,'cuda');p=model(x)
            assert (p['probabilities'][~x['query_mask']]==0).all()
            torch.testing.assert_close(p['probabilities'].sum(-1),torch.ones(len(idx),device='cuda'))
            decoded={m:decode_prediction(p,x,m,gamma=model.gate_gamma) for m in predictions}
            # Post-hoc evaluation targets never flow into inference or selection.
            eval_labels=[]
            for k in idx:
                sid=rows[k]['sample_id'];target=ds.valid_point(labels3.get(sid,{}).get('target_3d',{}))
                eval_labels.append(label_arrays(dict(labels2[sid],
                    target_xyz=target.tolist() if target is not None else [0.,0.,0.],
                    target_valid=target is not None,common_localization=target is not None and any(labels2[sid]['location_valid']))))
            y={k:torch.from_numpy(np.stack([r[k] for r in eval_labels])).cuda() for k in eval_labels[0]}
            eval_q={'3d':targets(y,x)}
            for j,k in enumerate(idx):
                row=rows[k];sid=row['sample_id'];l=labels2[sid]
                target=ds.valid_point(labels3.get(sid,{}).get('target_3d',{}))
                gt_eye=ds.valid_point(labels3.get(sid,{}).get('eye_3d',{}))
                mask=x['query_mask'][j].cpu().numpy();points=x['query_xyz_m'][j].cpu().numpy()[mask]
                probs=p['probabilities'][j].cpu().numpy()[mask]
                fi.npz(probdir/(sid.replace('/','__')+'.npz'),points=points,probabilities=probs,
                    q_3d=eval_q['3d'][0][j].cpu().numpy()[mask],q_valid=eval_q['3d'][1][j].cpu().numpy())
                cond=inp.cached(fold,sid);scale=float(cond['scene_scale_m']);eye=cond['eye_xyz']
                diagnostic=dict(sample_id=sid,candidate_count=len(points),entropy=float(-(probs*np.log(np.maximum(probs,1e-30))).sum()),
                                peak_probability=float(probs.max()))
                if target is not None:
                    nearest=float(np.linalg.norm(points-target,axis=1).min())
                    diagnostic.update(nearest_supported_distance_cm=nearest,covered_5pct_scene=nearest<=.05*scale,
                        target_in_round_cone=bool(fi.round_inside(target[None],eye,cond['direction_world'],cond['distance_interval_m'])[0]))
                    for method,(q,valid) in eval_q.items():
                        if valid[j]:
                            qn=q[j].cpu().numpy()[mask];qxyz=(qn[:,None]*points).sum(0)
                            diagnostic['q_'+method]=dict(mean_target_error_cm=float(np.linalg.norm(qxyz-target)),
                                peak_target_error_cm=float(np.linalg.norm(points[qn.argmax()]-target)),
                                entropy=float(-(qn*np.log(np.maximum(qn,1e-30))).sum()),
                                kl_q_p=float((qn*(np.log(np.maximum(qn,1e-30))-np.log(np.maximum(probs,1e-30)))).sum()))
                if target is not None:
                    diagnostic['initial_direction_error_degrees_input_eye']=ds.angle_deg(cond['direction_world'],target-eye)
                    diagnostic['auxiliary_direction_error_degrees_input_eye']=ds.angle_deg(p['auxiliary_direction'][j].cpu().numpy(),target-eye)
                diagnostics.append(diagnostic)
                for method,dec in decoded.items():
                    xyz=dec['gaze_xyz_m'][j].cpu().numpy();uv=dec['reprojected_uv'][j].cpu().numpy()
                    probability=dec['inout_probability'][j].cpu().numpy();z=dec['camera_z'][j].cpu().numpy()
                    assert np.isfinite(xyz).all() and np.isfinite(uv).all() and np.isfinite(probability).all()
                    views=[]
                    for v,view in enumerate(row['views']):
                        views.append(dict(camera=view['camera'],predicted_uv=uv[v].tolist(),predicted_camera_z=float(z[v]),
                            predicted_in_front=bool(z[v]>0),distance_2d=float(np.linalg.norm(uv[v]-l['uv'][v])) if l['location_valid'][v] else None,
                            inout_valid=bool(l['inout_valid'][v]),inout_gt=float(l['inout'][v]),inout_probability=float(probability[v]),
                            head_visible=view['head_bbox_xyxy'] is not None))
                    predictions[method][sid]=dict(sample_id=sid,status='predicted',gaze_xyz=xyz.tolist(),
                        distance_3d=float(np.linalg.norm(xyz-target)) if target is not None else None,
                        angle_degrees=ds.angle_deg(xyz-gt_eye,target-gt_eye) if target is not None and gt_eye is not None else None,
                        radial_error=float(np.linalg.norm(xyz-gt_eye)-np.linalg.norm(target-gt_eye)) if target is not None and gt_eye is not None else None,
                        estimated_eye_xyz=eye.tolist(),gaze_direction=((xyz-eye)/max(np.linalg.norm(xyz-eye),1e-8)).tolist(),views=views,candidate_count=len(points))
    failures=[]
    for i,row in enumerate(rows):
        if i in active_set:continue
        a=inp.audit_table(fold)[row['sample_id']]
        failures.append(dict(sample_id=row['sample_id'],status='abstained',gaze_xyz=None,views=[],
            reason=a['reason'],
            has_3d_gt=ds.valid_point(labels3.get(row['sample_id'],{}).get('target_3d',{})) is not None,
            valid_2d_views=sum(labels2[row['sample_id']]['location_valid']),valid_inout_views=sum(labels2[row['sample_id']]['inout_valid'])))
    failmap={r['sample_id']:r for r in failures};metrics={}
    for method,records in predictions.items():
        ordered=[records.get(r['sample_id'],failmap.get(r['sample_id'])) for r in rows]
        assert len(ordered)==len(rows) and all(r is not None for r in ordered)
        w1.jsonl(out/('predictions_'+method+'.jsonl'),ordered)
        metrics[method]=metrics_for([r for r in ordered if r['status']=='predicted'],'cm')
    w1.jsonl(out/'abstentions.jsonl',failures);w1.jsonl(out/'diagnostics.jsonl',diagnostics)
    atomic_json(out/'metrics.json',dict(status='complete',fold=fold,variant=variant,seed=seed,metrics=metrics,
        test_samples=len(rows),predicted_samples=len(active),input_abstentions=len(failures),
        all_test_ids_preserved=True,epoch=c['epoch'],val_loss=c['val_loss'],
        selected_checkpoint='best_3d.pt',checkpoint_metric=selection.METRIC,
        val_distance_3d_cm=c['val_distance_3d_cm'],protocol_sha256=c['protocol_sha256']))
    print('MIX400_3D_EVALUATED',fold,variant,seed,metrics['global_mean']['distance_3d']['mean'],flush=True)



def preflight(device='cuda',smoke=False):
    selection.verify_cases()
    import copy
    from experiments.gaze_visibility_count_v1 import run as original
    inp.verify(prepared=not smoke,deep=not smoke);torch.set_num_threads(2)
    audit=inp.split_audit();train_rows=[r for r in inp.rows() if r['split']=='train']
    labels=supervision_labels('mixed',train_rows)
    goodrows=[r for r in train_rows if labels[r['sample_id']]['common_localization']]
    chosen=[next(r for r in goodrows if r['scene']==f) for f in fi.FOLDS]
    chosen += [r for r in train_rows if not labels[r['sample_id']]['common_localization']][:2]
    chosen += [r for r in goodrows if r not in chosen][:8-len(chosen)]
    assert len(chosen)==8
    if smoke:
        for row in chosen:
            start=time.time();a=inp.parent.prepare_one(row)
            assert a['usable'];print('MIX400_3D_SMOKE_INPUT',row['sample_id'],a['supported'],time.time()-start,flush=True)
    data=Dataset(chosen,'mixed','C0400',labels)
    x,y,ids=data.batch(range(8),device)
    assert not set(ids)&{r['sample_id'] for r in inp.rows() if r['split']=='test'}
    q,valid=targets(y,x)
    missing=dict(x,depth_m=torch.full_like(x['depth_m'],float('nan')),depth_valid=torch.zeros_like(x['depth_valid']))
    torch.testing.assert_close(q,targets(y,missing)[0],rtol=0,atol=0)
    reports=[]
    for seed in inp.SEEDS:
        model,args,_=build_model('C0400',seed);reference,_,_=original.build_model('C0400',seed)
        digest=w1.state_hash(model);assert digest==w1.state_hash(reference)
        model=model.to(device);reference=reference.to(device)
        with torch.no_grad():
            p,expected=model(x),reference(x)
            for k in ['probabilities','gaze_xyz_m','inout_probability','auxiliary_direction']:
                torch.testing.assert_close(p[k],expected[k],rtol=0,atol=0)
            torch.testing.assert_close(loss(p,y,x,1.)[0],original.loss(expected,y,x,1.)[0],rtol=0,atol=0)
            assert torch.isfinite(p['gaze_xyz_m']).all() and (p['probabilities'][~x['query_mask']]==0).all()
            before=float(loss(p,y,x,1.)[0]);neutral=model(missing)
            assert (neutral['occlusion_weight']==1).all()
        del reference,p,expected,neutral
        optimizer=torch.optim.Adam(model.parameters(),lr=1e-4)
        if device=='cuda':torch.cuda.reset_peak_memory_stats()
        for _ in range(8):
            optimizer.zero_grad(set_to_none=True);value,_=loss(model(x),y,x,1.);assert torch.isfinite(value)
            value.backward();assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
            assert model.direction_head.weight.grad.abs().sum()>0
            assert model.blocks[0].q.weight.grad.abs().sum()>0
            optimizer.step()
        with torch.no_grad():after=float(loss(model(x),y,x,1.)[0])
        assert after<before,(seed,before,after)
        state=copy.deepcopy(model.state_dict());opt=copy.deepcopy(optimizer.state_dict())
        def step():
            optimizer.zero_grad(set_to_none=True);loss(model(x),y,x,1.)[0].backward();optimizer.step()
        step();expected=w1.state_hash(model)
        model.load_state_dict(state);optimizer.load_state_dict(opt);step()
        assert w1.state_hash(model)==expected
        # Complete train/validation epoch code paths run on the same labeled training-only batch.
        if device=='cuda':
            measured=run_epoch(model,data,np.arange(8));assert np.isfinite(measured['loss'])
            assert measured['distance_3d_cm'] is not None
        reports.append(dict(seed=seed,initial_sha256=digest,before=before,after=after,resume_exact=True,
            parent_forward_loss_bitwise_equal=True,peak_gpu_gb=torch.cuda.max_memory_allocated()/1e9 if device=='cuda' else None))
        print('MIX400_3D_CHECK',device,seed,before,after,flush=True)
        del model,optimizer,state,opt
        if device=='cuda':torch.cuda.empty_cache()
    atomic_json(OUT/('cpu_smoke.json' if smoke else 'preflight.json'),dict(status='passed',device=device,
        protocol_sha256=file_hash(OUT/'protocol.json'),results=reports,samples=ids,split_audit=audit))


def aggregate():
    import csv
    inp.verify()
    values=[];scene_table=[]
    for seed in inp.SEEDS:
        d=run_dir('mixed','C0400',seed);m=json.loads((d/'evaluation/metrics.json').read_text())
        assert m['status']=='complete' and m['protocol_sha256']==file_hash(OUT/'protocol.json')
        h=json.loads((d/'history.json').read_text())
        for decoder in inp.POLICY['decoders']:
            metric=m['metrics'][decoder]
            assert m['selected_checkpoint']=='best_3d.pt' and m['checkpoint_metric']==selection.METRIC
            values.append(dict(seed=seed,decoder=decoder,epoch=m['epoch'],epochs=len(h),val_distance_3d_cm=m['val_distance_3d_cm'],
                distance_3d_cm=metric['distance_3d']['mean'],distance_2d=metric['distance_2d_normalized']['mean'],
                angle_degrees=metric['angle_degrees_using_evaluation_gt_eye']['mean'],inout_ap=metric['inout_ap'],
                test_samples=m['test_samples'],abstentions=m['input_abstentions'],
                train_seconds_median=float(np.median([a['train_seconds'] for a in h])),
                val_seconds_median=float(np.median([a['val_seconds'] for a in h]))))
            records=read_jsonl(d/'evaluation'/('predictions_'+decoder+'.jsonl'))
            for scene in fi.FOLDS:
                subset=[r for r in records if r['sample_id'].startswith(scene+'/') and r['status']=='predicted']
                mm=metrics_for(subset,'cm')
                scene_table.append(dict(seed=seed,decoder=decoder,scene=scene,predicted_samples=len(subset),
                    distance_3d_cm=mm['distance_3d']['mean'],distance_2d=mm['distance_2d_normalized']['mean'],inout_ap=mm['inout_ap']))
    primary=[r for r in values if r['decoder']=='global_mean']
    summary={k:dict(mean=float(np.mean([r[k] for r in primary])),std_population=float(np.std([r[k] for r in primary])))
        for k in ['distance_3d_cm','distance_2d','angle_degrees','inout_ap']}
    atomic_json(OUT/'summary.json',dict(status='complete',primary=summary,per_seed=values,per_scene=scene_table,
        protocol_sha256=file_hash(OUT/'protocol.json'),note='Pooled mixed-scene 215 test samples, not leave-scene-out; validation 3D point error selects checkpoint.'))
    for name,table in [('per_seed',values),('per_scene',scene_table)]:
        with (OUT/(name+'.csv')).open('w') as f:
            writer=csv.DictWriter(f,fieldnames=list(table[0]));writer.writeheader();writer.writerows(table)
    lines=['# 混合场景/Frame 8:1:1，C0400','',
        '1720训练/215验证/215测试；按验证3D点平均欧氏误差选checkpoint；主解码global_mean。','',
        '|seed|3D cm|2D norm|AP|best epoch|训练轮数|训练秒/轮|验证秒/轮|','|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in primary:
        lines.append(f'|{r["seed"]}|{r["distance_3d_cm"]:.3f}|{r["distance_2d"]:.4f}|{r["inout_ap"]:.4f}|{r["epoch"]}|{r["epochs"]}|{r["train_seconds_median"]:.1f}|{r["val_seconds_median"]:.1f}|')
    lines += ['',f'双seed 3D：{summary["distance_3d_cm"]["mean"]:.3f} ± {summary["distance_3d_cm"]["std_population"]:.3f} cm。',
        '人物和相邻frame允许跨集合；本结果不与留场景四折宏平均直接混排。']
    (OUT/'report.md').write_text('\n'.join(lines)+'\n')


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['selection_check','preflight','task','aggregate'])
    p.add_argument('--seed',type=int,choices=inp.SEEDS,default=42);p.add_argument('--shard',type=int)
    a=p.parse_args()
    if a.stage=='selection_check':
        inp.verify(prepared=False)
        atomic_json(OUT/'selection_check.json',dict(selection.verify_cases(),protocol_sha256=file_hash(OUT/'protocol.json')))
        print('SELECTION_CHECK_PASSED',flush=True)
    elif a.stage=='preflight':preflight()
    elif a.stage=='aggregate':aggregate()
    else:
        d=run_dir('mixed','C0400',a.seed);d.mkdir(parents=True,exist_ok=True)
        with (d/'task.lock').open('w') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            train('mixed','C0400',a.seed);evaluate('mixed','C0400',a.seed)

if __name__=='__main__':main()
