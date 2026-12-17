"""Frozen angular WSE experiment: controls, bidirectional interaction, occlusion."""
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
from cvgte.evaluation import metrics_for
from . import inputs as inp
from .model import InteractionScorer

OUT=inp.OUT
FOLDS=inp.FOLDS
VARIANTS=inp.VARIANTS
Dataset=inp.Dataset
supervision_labels=ft.supervision_labels
label_arrays=ft.label_arrays


def run_dir(fold,variant,seed):return OUT/fold/f'seed{seed}'/variant


def build_model(variant,seed):
    spec=VARIANTS[variant]
    args=dict(rounds=spec['rounds'],occlusion=spec['occlusion'],semantic_dim=1152,dimension=128,heads=4,gate_gamma=10.)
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
    return totals

def train(fold, variant, seed):
    inp.verify(fold)
    pre = json.loads((OUT/'preflight.json').read_text())
    assert pre['status']=='passed' and pre['protocol_sha256']==file_hash(OUT/'protocol.json')
    d = run_dir(fold,variant,seed); d.mkdir(parents=True,exist_ok=True)
    if (d/'run.json').exists() and json.loads((d/'run.json').read_text())['status']=='complete':
        return
    spec = VARIANTS[variant];rows=ds.rows_for(fold)
    tr=[r for r in rows if r['split']=='train'];va=[r for r in rows if r['split']=='val']
    td=Dataset(tr,fold,variant,supervision_labels(fold,tr));vd=Dataset(va,fold,variant,supervision_labels(fold,va))
    ti,vi=td.usable_indices(),vd.usable_indices();assert len(ti) and len(vi)
    model,args,source=build_model(variant,seed);ih=w1.state_hash(model)
    seed_everything(seed);model=model.cuda()
    optimizer=torch.optim.Adam(model.parameters(),lr=1e-4)
    ph=file_hash(OUT/'protocol.json')
    atomic_json(d/'config.json',dict(fold=fold,variant=variant,seed=seed,factors=spec,policy=inp.POLICY,
        initial_state_sha256=ih,model_arguments=args,init=source,protocol_sha256=ph,
        prepared_sha256=file_hash(OUT/fold/'prepared.json')))
    first=1;best=float('inf');bad=0;history=[];start=time.time()
    if (d/'last.pt').exists():
        c=torch.load(d/'last.pt',map_location='cpu',weights_only=False)
        assert c['initial_state_sha256']==ih and c['protocol_sha256']==ph and c['seed']==seed and c['variant']==variant
        model.load_state_dict(c['state_dict']);optimizer.load_state_dict(c['optimizer'])
        first=c['epoch']+1;best=c['best'];bad=c['bad'];history=c['history']
        torch.set_rng_state(c['rng_cpu']);torch.cuda.set_rng_state_all(c['rng_cuda'])
        np.random.set_state(c['rng_numpy']);random.setstate(c['rng_python'])
    for epoch in range(first,101):
        if bad>=10:break
        full=np.random.default_rng(seed+epoch).permutation(len(tr))
        order=full[np.isin(full,ti)]
        training=run_epoch(model,td,order,optimizer)
        with torch.no_grad():validation=run_epoch(model,vd,vi)
        assert np.isfinite(training['loss']) and np.isfinite(validation['loss'])
        entry=dict(epoch=epoch,train=training,val=validation,seconds=time.time()-start,
            full_order_sha256=hashlib.sha256('\n'.join(tr[i]['sample_id'] for i in full).encode()).hexdigest())
        history.append(entry);print('INTERACTION_EPOCH',fold,variant,seed,json.dumps(entry),flush=True)
        info=dict(state_dict=model.state_dict(),model_arguments=args,fold=fold,variant=variant,seed=seed,
            epoch=epoch,val_loss=validation['loss'],initial_state_sha256=ih,protocol_sha256=ph)
        if validation['loss']<best:
            best,bad=validation['loss'],0
            torch.save(info,d/'best.pt.tmp');(d/'best.pt.tmp').replace(d/'best.pt')
        else:bad+=1
        torch.save(dict(info,optimizer=optimizer.state_dict(),best=best,bad=bad,history=history,
            rng_cpu=torch.get_rng_state(),rng_cuda=torch.cuda.get_rng_state_all(),
            rng_numpy=np.random.get_state(),rng_python=random.getstate()),d/'last.pt.tmp')
        (d/'last.pt.tmp').replace(d/'last.pt');atomic_json(d/'history.json',history)
        atomic_json(d/'run.json',dict(status='training',fold=fold,variant=variant,seed=seed,epoch=epoch,
            best_validation_loss=best,initial_state_sha256=ih,protocol_sha256=ph,
            training_samples=len(ti),validation_samples=len(vi),seconds=time.time()-start))
    assert history
    status=json.loads((d/'run.json').read_text());status['status']='complete';atomic_json(d/'run.json',status)
    del model,optimizer;torch.cuda.empty_cache()

def evaluate(fold, variant, seed):
    inp.verify(fold);d=run_dir(fold,variant,seed);out=d/'evaluation';out.mkdir(parents=True,exist_ok=True)
    assert json.loads((d/'run.json').read_text())['status']=='complete'
    c=torch.load(d/'best.pt',map_location='cpu',weights_only=True)
    assert c['protocol_sha256']==file_hash(OUT/'protocol.json')
    model,_,_=build_model(variant,seed);assert w1.state_hash(model)==c['initial_state_sha256']
    model.load_state_dict(c['state_dict']);model=model.cuda().eval()
    rows=[r for r in ds.rows_for(fold) if r['split']=='test'];data=Dataset(rows,fold,variant)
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
                cond=fi.cached(fold,sid);scale=float(cond['scene_scale_m']);eye=cond['eye_xyz']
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
        all_test_ids_preserved=True,epoch=c['epoch'],val_loss=c['val_loss'],protocol_sha256=c['protocol_sha256']))
    print('INTERACTION_EVALUATED',fold,variant,seed,metrics['global_mean']['distance_3d']['mean'],flush=True)


def preflight(smoke=False):
    inp.verify(prepared=not smoke,deep=not smoke)
    from .tests import run as tests
    tests();torch.set_num_threads(2)
    reports=[];initial={}
    for fold in ([FOLDS[0]] if smoke else FOLDS):
        rows=[r for r in ds.rows_for(fold) if r['split']=='train']
        labels=supervision_labels(fold,rows)
        pa=fi.audit_table(fold)
        ready=[r for r in rows if pa[r['sample_id']]['cache_sha256']]
        spatial=[r for r in ready if labels[r['sample_id']]['common_localization']]
        chosen=[next(r for r in spatial if r['scene']==s) for s in FOLDS if s!=fold]
        chosen += [r for r in ready if not labels[r['sample_id']]['common_localization']][:2]
        chosen += [r for r in spatial if r not in chosen][:8-len(chosen)]
        assert len(chosen)==8
        if smoke:
            # Stage genuine input-only caches before any formal preparation;
            # full preparation later recomputes and checks bytewise equality.
            for row in chosen:
                sid=row['sample_id'];c=fi.cached(fold,sid)
                with np.load(row['cache_path']) as z:
                    a={k:z[k] for k in ['proposal_cloud','K','RT','image_hw','depth_m','depth_valid']}
                points,ids,meta=inp.sampling.select(a['proposal_cloud'],c['eye_xyz'],c['direction_world'],
                    c['distance_interval_m'],c['scene_scale_m'],sid)
                mask=fi.input_mask(points,a);assert mask.any()
                fi.npz(inp.cache_path(fold,sid),points=points,mask=mask,source_indices=ids)
                print('SMOKE_CANDIDATES',sid,meta['selected_histogram'],flush=True)
        x,y,ids=Dataset(chosen,fold,'G01',labels).batch(range(8),'cuda')
        q,good=targets(y,x)
        changed=dict(x,depth_m=torch.full_like(x['depth_m'],float('nan')),
                     depth_valid=torch.zeros_like(x['depth_valid']))
        torch.testing.assert_close(q,targets(y,changed)[0],rtol=0,atol=0)
        assert (q[~x['query_mask']]==0).all() and torch.isfinite(q).all()
        for variant,spec in VARIANTS.items():
            for seed in [42,43]:
                model,_,_=build_model(variant,seed);digest=w1.state_hash(model)
                if seed in initial:assert digest==initial[seed]
                initial[seed]=digest
            model,_,_=build_model(variant,42);model=model.cuda()
            if variant=='G01':
                original,_,_=ft.build_model('new',42);original=original.cuda()
                with torch.no_grad():
                    expected=original(x);actual=model(x)
                    for key in ['probabilities','inout_probability','gaze_xyz_m']:
                        torch.testing.assert_close(actual[key],expected[key],rtol=0,atol=0)
                del original,expected,actual
            else:
                with torch.no_grad():
                    pred=model(x);neutral=model(changed)
                    if variant=='G02':torch.testing.assert_close(pred['probabilities'],neutral['probabilities'],rtol=0,atol=0)
                    if variant=='G03':assert (neutral['occlusion_weight']==1).all()
                del pred,neutral
            optimizer=torch.optim.Adam(model.parameters(),lr=1e-4);torch.cuda.reset_peak_memory_stats()
            with torch.no_grad():
                prediction=model(x);before=float(loss(prediction,y,x,spec['direction_weight'])[0])
                for method in ['global_mean','argmax','local_mean']:
                    decoded=decode_prediction(prediction,x,method,gamma=model.gate_gamma)
                    assert torch.isfinite(decoded['gaze_xyz_m']).all()
                assert (prediction['probabilities'][~x['query_mask']]==0).all()
                torch.testing.assert_close(prediction['probabilities'].sum(-1),torch.ones(8,device='cuda'))
            del prediction,decoded
            for _ in range(8):
                optimizer.zero_grad(set_to_none=True);value,_=loss(model(x),y,x,spec['direction_weight'])
                assert torch.isfinite(value);value.backward()
                assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
                if spec['rounds']:
                    assert model.blocks[0].q.weight.grad.abs().sum()>0
                    assert model.blocks[0].reverse_gate.weight.grad.abs().sum()>0
                    assert model.direction_head.weight.grad.abs().sum()>0
                optimizer.step()
            with torch.no_grad():after=float(loss(model(x),y,x,spec['direction_weight'])[0])
            assert after<before,(fold,variant,before,after)
            # Verify resume, including the optimizer state, on a real CUDA step.
            import copy
            state=copy.deepcopy(model.state_dict());opt=copy.deepcopy(optimizer.state_dict())
            rng=torch.get_rng_state();cuda_rng=torch.cuda.get_rng_state_all()
            def step():
                optimizer.zero_grad(set_to_none=True)
                value,_=loss(model(x),y,x,spec['direction_weight']);value.backward();optimizer.step()
            step();expected=w1.state_hash(model)
            model.load_state_dict(state);optimizer.load_state_dict(opt)
            torch.set_rng_state(rng);torch.cuda.set_rng_state_all(cuda_rng);step()
            assert expected==w1.state_hash(model)
            reports.append(dict(fold=fold,variant=variant,before=before,after=after,samples=ids,
                spatial_samples=int(good.sum()),peak_gpu_gb=torch.cuda.max_memory_allocated()/1e9,
                resume_exact=True))
            print('INTERACTION_PREFLIGHT',fold,variant,before,after,flush=True)
            del model,optimizer,state,opt;torch.cuda.empty_cache()
        del x,y,q,changed;torch.cuda.empty_cache()
    assert initial[42]!=initial[43]
    atomic_json(OUT/('smoke.json' if smoke else 'preflight.json'),dict(status='passed',results=reports,
        protocol_sha256=file_hash(OUT/'protocol.json'),initial_states=initial))


def aggregate():
    import csv
    inp.verify()
    keys=['distance_3d','distance_2d_normalized','angle_degrees_using_evaluation_gt_eye','inout_ap']
    specs=dict(F08=dict(rounds=None,occlusion=False,direction_weight=0.),**VARIANTS)
    reports={};records={};common={}
    for fold in FOLDS:
        common[fold]=None
        for variant in specs:
            for seed in [42,43]:
                out=(ft.run_dir if variant=='F08' else run_dir)(fold,variant,seed)/'evaluation'
                report=json.loads((out/'metrics.json').read_text());assert report['status']=='complete'
                reports[fold,variant,seed]=report
                rows=read_jsonl(out/'predictions_global_mean.jsonl');records[fold,variant,seed]=rows
                ids={r['sample_id'] for r in rows if r['status']=='predicted'}
                common[fold]=ids if common[fold] is None else common[fold]&ids
    val=lambda m,k:m[k] if k=='inout_ap' else m[k]['mean']
    table=[];seed_metrics={};decoder_table=[];direction_table=[]
    for variant,spec in specs.items():
        for seed in [42,43]:
            means={k:float(np.mean([val(reports[f,variant,seed]['metrics']['global_mean'],k) for f in FOLDS])) for k in keys}
            shared=[metrics_for([r for r in records[f,variant,seed] if r['sample_id'] in common[f]],'cm') for f in FOLDS]
            means.update({k+'_common':float(np.mean([val(m,k) for m in shared])) for k in keys})
            seed_metrics[variant,seed]=means
            methods=['global_mean','argmax'] if variant=='F08' else ['global_mean','argmax','local_mean']
            for method in methods:
                decoder_table.append(dict(variant=variant,seed=seed,decoder=method,
                    **{k:float(np.mean([val(reports[f,variant,seed]['metrics'][method],k) for f in FOLDS])) for k in keys}))
            if variant!='F08':
                diag={f:read_jsonl(run_dir(f,variant,seed)/'evaluation/diagnostics.jsonl') for f in FOLDS}
                direction_table.append(dict(variant=variant,seed=seed,**{k:float(np.mean([
                    np.mean([r[k] for r in diag[f] if k in r]) for f in FOLDS])) for k in
                    ['initial_direction_error_degrees_input_eye','auxiliary_direction_error_degrees_input_eye']}))
        entry=dict(variant=variant,**spec)
        for k in seed_metrics[variant,42]:
            values=[seed_metrics[variant,s][k] for s in [42,43]]
            entry[k+'_mean']=float(np.mean(values));entry[k+'_std_population']=float(np.std(values))
        entry['abstentions_per_seed']=sum(reports[f,variant,42]['input_abstentions'] for f in FOLDS)
        entry['rejection_rate']=entry['abstentions_per_seed']/2150;table.append(entry)
    atomic_json(OUT/'summary.json',dict(status='complete',table=table,decoder_table=decoder_table,
        direction_table=direction_table,seed_metrics={str(k):v for k,v in seed_metrics.items()},
        common_ids={f:sorted(v) for f,v in common.items()},
        notes='Global mean preregistered primary. Local mean and argmax supplementary; no test selection. F08 historical context has hard cone and parent localization gate. Two seeds exploratory.'))
    for name,rows in [('table',table),('decoders',decoder_table),('directions',direction_table)]:
        with (OUT/(name+'.csv')).open('w') as fp:
            w=csv.DictWriter(fp,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    lines=['# 角度密度WSE与方向—点交互','',
        'G01只改候选；G02在G01上加入两轮交互和方向辅助损失；G03在G02上加入遮挡权重。',
        '各组双seed、四折；主输出global_mean。F08为历史参照。','',
        '|组|3D cm ↓|共同样本3D cm ↓|2D归一化 ↓|拒绝率|','|---|---:|---:|---:|---:|']
    for r in table:
        lines.append(f'|{r["variant"]}|{r["distance_3d_mean"]:.3f} ± {r["distance_3d_std_population"]:.3f}|'
            f'{r["distance_3d_common_mean"]:.3f}|{r["distance_2d_normalized_mean"]:.4f}|{r["rejection_rate"]:.2%}|')
    (OUT/'report.md').write_text('\n'.join(lines)+'\n')


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['smoke','preflight','task','aggregate','prepare','finalize'])
    p.add_argument('--fold',choices=FOLDS);p.add_argument('--variant',choices=VARIANTS)
    p.add_argument('--seed',type=int,choices=[42,43],default=42)
    p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=16)
    a=p.parse_args()
    if a.stage=='smoke':preflight(True)
    elif a.stage=='preflight':preflight()
    elif a.stage=='aggregate':aggregate()
    elif a.stage=='prepare':inp.prepare(a.fold,a.shard,a.shards)
    elif a.stage=='finalize':inp.finalize(a.shards)
    else:
        if not a.fold or not a.variant:p.error('--fold and --variant required')
        d=run_dir(a.fold,a.variant,a.seed);d.mkdir(parents=True,exist_ok=True)
        with (d/'task.lock').open('w') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            train(a.fold,a.variant,a.seed);evaluate(a.fold,a.variant,a.seed)


if __name__=='__main__':main()
