"""Absolute visibility, Gaussian soft cone and candidate-count study."""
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
    inp.verify(fold,prepared=VARIANTS[variant]['budget']!=1200)
    pre = json.loads((OUT/('smoke.json' if VARIANTS[variant]['budget']==1200 else 'preflight.json')).read_text())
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
        prepared_sha256=file_hash((inp.parent.OUT if spec['budget']==1200 else OUT)/fold/'prepared.json')))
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
        history.append(entry);print('COUNT_EPOCH',fold,variant,seed,json.dumps(entry),flush=True)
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
    inp.verify(fold,prepared=VARIANTS[variant]['budget']!=1200);d=run_dir(fold,variant,seed);out=d/'evaluation';out.mkdir(parents=True,exist_ok=True)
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
        a=(inp.parent.audit_table(fold) if VARIANTS[variant]['budget']==1200 else inp.audit_table(fold))[row['sample_id']]
        failures.append(dict(sample_id=row['sample_id'],status='abstained',gaze_xyz=None,views=[],
            reason=a.get('budgets',{}).get(str(VARIANTS[variant]['budget']),{}).get('reason',a['reason']),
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
    print('COUNT_EVALUATED',fold,variant,seed,metrics['global_mean']['distance_3d']['mean'],flush=True)


def preflight(smoke=False):
    inp.verify(prepared=not smoke,deep=not smoke)
    from .tests import run as tests
    from experiments.gaze_interaction_v1 import run as old
    import copy
    checks=tests();torch.set_num_threads(2);reports=[];initial={};replayed=[]
    for fold in FOLDS:
        rows=[r for r in ds.rows_for(fold) if r['split']=='train'];labels=supervision_labels(fold,rows)
        ready=[r for r in rows if inp.parent.audit_table(fold)[r['sample_id']]['usable']]
        spatial=[r for r in ready if labels[r['sample_id']]['common_localization']]
        chosen=[next(r for r in spatial if r['scene']==s) for s in FOLDS if s!=fold]
        chosen += [r for r in ready if not labels[r['sample_id']]['common_localization']][:2]
        chosen += [r for r in spatial if r not in chosen][:8-len(chosen)]
        x,y,ids=Dataset(chosen,fold,'V1200',labels).batch(range(8),'cuda')
        original_x,_,_=old.Dataset(chosen,fold,'G03',labels).batch(range(8),'cuda')
        for k in x:torch.testing.assert_close(x[k],original_x[k],rtol=0,atol=0,equal_nan=True)
        del original_x
        # Exact replay of the completed G03 model on both trained seeds.
        for seed in [42,43]:
            legacy,_,_=old.build_model('G03',seed)
            replay=InteractionScorer(absolute=False,cone=False)
            checkpoint=torch.load(old.run_dir(fold,'G03',seed)/'best.pt',map_location='cpu',weights_only=True)
            legacy.load_state_dict(checkpoint['state_dict']);replay.load_state_dict(checkpoint['state_dict'])
            legacy=legacy.cuda().eval();replay=replay.cuda().eval()
            with torch.no_grad():
                a,b=legacy(x),replay(x)
                for key in ['probabilities','gaze_xyz_m','inout_probability','auxiliary_direction']:
                    torch.testing.assert_close(a[key],b[key],rtol=0,atol=0)
            replayed.append(dict(fold=fold,seed=seed,bitwise_equal=True))
            del legacy,replay,checkpoint,a,b
        del x,y
        variants=(['V1200','C1200'] if smoke else (list(VARIANTS) if fold==FOLDS[0] else ['V1200','C0050','C1200']))
        for variant in variants:
            x,y,ids=Dataset(chosen,fold,variant,labels).batch(range(8),'cuda');spec=VARIANTS[variant]
            q,good=targets(y,x)
            changed=dict(x,depth_m=torch.full_like(x['depth_m'],float('nan')),depth_valid=torch.zeros_like(x['depth_valid']))
            torch.testing.assert_close(q,targets(y,changed)[0],rtol=0,atol=0)
            for seed in [42,43]:
                model,_,_=build_model(variant,seed);digest=w1.state_hash(model)
                if seed in initial:assert digest==initial[seed]
                initial[seed]=digest
            model,_,_=build_model(variant,42);model=model.cuda();optimizer=torch.optim.Adam(model.parameters(),lr=1e-4)
            torch.cuda.reset_peak_memory_stats()
            with torch.no_grad():
                p=model(x);before=float(loss(p,y,x,1.)[0]);neutral=model(changed)
                assert (neutral['occlusion_weight']==1).all()
                torch.testing.assert_close(neutral['point_visibility'][x['query_mask']],torch.ones_like(neutral['point_visibility'][x['query_mask']]))
                assert torch.isfinite(p['point_visibility']).all()
                assert (p['probabilities'][~x['query_mask']]==0).all()
                # Arbitrary padded coordinates cannot influence predictions.
                pad=dict(x,query_xyz_m=torch.cat([x['query_xyz_m'],torch.full((8,3,3),1e5,device='cuda')],1),
                    query_mask=torch.cat([x['query_mask'],torch.zeros(8,3,dtype=torch.bool,device='cuda')],1))
                pp=model(pad)
                torch.testing.assert_close(p['gaze_xyz_m'],pp['gaze_xyz_m'],rtol=2e-5,atol=2e-4)
                assert (pp['probabilities'][:,-3:]==0).all()
                for method in ['global_mean','argmax','local_mean']:
                    assert torch.isfinite(decode_prediction(p,x,method,gamma=model.gate_gamma)['gaze_xyz_m']).all()
            del p,neutral,pp,pad
            for _ in range(8):
                optimizer.zero_grad(set_to_none=True);value,_=loss(model(x),y,x,1.)
                assert torch.isfinite(value);value.backward()
                assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
                assert model.blocks[0].q.weight.grad.abs().sum()>0
                assert model.blocks[0].reverse_gate.weight.grad.abs().sum()>0
                assert model.direction_head.weight.grad.abs().sum()>0
                optimizer.step()
            with torch.no_grad():after=float(loss(model(x),y,x,1.)[0])
            assert after<before,(fold,variant,before,after)
            resume=None
            if variant=='C1200':
                state=copy.deepcopy(model.state_dict());opt=copy.deepcopy(optimizer.state_dict())
                rng=torch.get_rng_state();cuda_rng=torch.cuda.get_rng_state_all()
                def step():
                    optimizer.zero_grad(set_to_none=True);loss(model(x),y,x,1.)[0].backward();optimizer.step()
                step();expected=w1.state_hash(model)
                model.load_state_dict(state);optimizer.load_state_dict(opt)
                torch.set_rng_state(rng);torch.cuda.set_rng_state_all(cuda_rng);step()
                assert expected==w1.state_hash(model);resume=True;del state,opt
            reports.append(dict(fold=fold,variant=variant,before=before,after=after,samples=ids,
                spatial_samples=int(good.sum()),peak_gpu_gb=torch.cuda.max_memory_allocated()/1e9,
                resume_exact=resume))
            print('COUNT_PREFLIGHT',fold,variant,before,after,flush=True)
            del model,optimizer,x,y,q,changed;torch.cuda.empty_cache()
    assert initial[42]!=initial[43]
    atomic_json(OUT/('smoke.json' if smoke else 'preflight.json'),dict(status='passed',results=reports,
        checks=checks,baseline_replay=replayed,protocol_sha256=file_hash(OUT/'protocol.json'),initial_states=initial))


def aggregate():
    import csv
    from experiments.gaze_interaction_v1 import run as old
    inp.verify()
    keys=['distance_3d','distance_2d_normalized','angle_degrees_using_evaluation_gt_eye','inout_ap']
    specs=dict(G03=dict(budget=1200,absolute=False,cone=False),**VARIANTS)
    reports={};records={};common={};table=[];seed_metrics={};decoder_table=[]
    directory=lambda f,v,s:(old.run_dir if v=='G03' else run_dir)(f,v,s)
    for fold in FOLDS:
        common[fold]=None
        for variant in specs:
            for seed in [42,43]:
                out=directory(fold,variant,seed)/'evaluation'
                report=json.loads((out/'metrics.json').read_text());assert report['status']=='complete'
                reports[fold,variant,seed]=report
                rows=read_jsonl(out/'predictions_global_mean.jsonl');records[fold,variant,seed]=rows
                ids={r['sample_id'] for r in rows if r['status']=='predicted'}
                common[fold]=ids if common[fold] is None else common[fold]&ids
    val=lambda m,k:m[k] if k=='inout_ap' else m[k]['mean']
    for variant,spec in specs.items():
        timing=[];epochs=[];coverage=[];counts=[];rejections=[];peak=[]
        for seed in [42,43]:
            means={k:float(np.mean([val(reports[f,variant,seed]['metrics']['global_mean'],k) for f in FOLDS])) for k in keys}
            shared=[metrics_for([r for r in records[f,variant,seed] if r['sample_id'] in common[f]],'cm') for f in FOLDS]
            means.update({k+'_common':float(np.mean([val(m,k) for m in shared])) for k in keys})
            seed_metrics[variant,seed]=means
            for method in ['global_mean','argmax','local_mean']:
                decoder_table.append(dict(variant=variant,seed=seed,decoder=method,
                    **{k:float(np.mean([val(reports[f,variant,seed]['metrics'][method],k) for f in FOLDS])) for k in keys}))
            rejections.append(sum(reports[f,variant,seed]['input_abstentions'] for f in FOLDS))
            for fold in FOLDS:
                d=directory(fold,variant,seed);history=json.loads((d/'history.json').read_text())
                times=[r['seconds'] for r in history];timing.extend(np.diff([0]+times).tolist());epochs.append(len(history))
                if seed==42:
                    diag=read_jsonl(d/'evaluation/diagnostics.jsonl')
                    counts.extend(r['candidate_count'] for r in diag)
                    coverage.append(np.mean([r['nearest_supported_distance_cm'] for r in diag if 'nearest_supported_distance_cm' in r]))
        entry=dict(variant=variant,budget=spec['budget'],absolute=spec['absolute'],soft_cone=spec['cone'])
        for k in seed_metrics[variant,42]:
            values=[seed_metrics[variant,s][k] for s in [42,43]]
            entry[k+'_mean']=float(np.mean(values));entry[k+'_std_population']=float(np.std(values))
        entry.update(abstentions_seed42=rejections[0],abstentions_seed43=rejections[1],
            epoch_seconds_median=float(np.median(timing)),epochs_mean=float(np.mean(epochs)),
            actual_supported_min=int(min(counts)),actual_supported_median=float(np.median(counts)),
            actual_supported_max=int(max(counts)),nearest_candidate_cm_macro=float(np.mean(coverage)))
        table.append(entry)
    atomic_json(OUT/'summary.json',dict(status='complete',table=table,decoder_table=decoder_table,
        seed_metrics={str(k):v for k,v in seed_metrics.items()},common_ids={f:sorted(v) for f,v in common.items()},
        notes='Global mean primary. Two seeds exploratory. Report full and common support, abstentions, actual counts. Wall epoch times include validation, saving and shared cluster contention. Gaussian cone is our adaptation, not Gaze-LLE reproduction.'))
    for name,rows in [('table',table),('decoders',decoder_table)]:
        with (OUT/(name+'.csv')).open('w') as fp:
            w=csv.DictWriter(fp,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    lines=['# 绝对可见置信度、软视锥与候选点数量','',
        'G03为冻结基线；V1200只修复绝对可见置信度；C组增加高斯软视锥并比较10档取点数量。',
        '双seed、四折；主输出global_mean；高斯软视锥是本工程适配，并非原版Gaze-LLE公式。','',
        '|组|预算|3D cm ↓|共同样本3D cm ↓|2D归一化 ↓|有效点数中位数|最近候选 cm ↓|每轮中位秒|',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in table:
        lines.append(f'|{r["variant"]}|{r["budget"]}|{r["distance_3d_mean"]:.3f} ± {r["distance_3d_std_population"]:.3f}|'
            f'{r["distance_3d_common_mean"]:.3f}|{r["distance_2d_normalized_mean"]:.4f}|'
            f'{r["actual_supported_median"]:.0f}|{r["nearest_candidate_cm_macro"]:.3f}|{r["epoch_seconds_median"]:.2f}|')
    (OUT/'report.md').write_text('\n'.join(lines)+'\n')


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['smoke','preflight','task','aggregate','prepare','finalize'])
    p.add_argument('--fold',choices=FOLDS);p.add_argument('--variant',choices=VARIANTS)
    p.add_argument('--seed',type=int,choices=[42,43],default=42)
    p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=32)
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
