"""Crossed supervision/scorer/sampler experiment on frozen six-view geometry."""
import argparse
import fcntl
import hashlib
import itertools
import json
import random
import time

import numpy as np
import torch
from torch.nn import functional as F

from . import factorial_inputs as fi
from . import direction_swap_experiment as ds, semantic_study as ss, w_series as w1
from .model import target_distribution
from .model_surface_masked import SurfaceDecoder
from .model_w7_person_view import PersonViewScorer
from .w8_gt2d_supervision import legacy_geometry
from .w6_supervision import target_3d
from .training import atomic_json, read_jsonl, file_hash, seed_everything, loss_parameters
from .uniform_decode import decode_prediction
from .evaluation import metrics_for

OUT = fi.OUT
FOLDS = fi.FOLDS
VARIANTS = fi.VARIANTS
CONDITION_KEYS = ('eye_xyz','local_frame','head_uv','head_point_valid','head_valid','head_metadata')


def run_dir(fold, variant, seed):
    return OUT/fold/f'seed{seed}'/variant


def build_model(scorer, seed):
    if scorer == 'old':
        base, args, source = ss.build_model(w1.SPEC, seed)
        model = SurfaceDecoder(**args)
        model.load_state_dict(base.state_dict())
        assert w1.state_hash(model) == w1.state_hash(base)
    else:
        assert scorer == 'new'
        args = dict(semantic_dim=1152, dimension=128, heads=4, gate_gamma=10.)
        seed_everything(seed)
        model = PersonViewScorer(**args)
        source = f'fresh W7 architecture seed {seed}'
    return model, args, source


def supervision_labels(fold, rows):
    assert rows and all(r['split'] in ['train','val'] for r in rows), 'Test labels prohibited in training loader'
    splits = {r['split'] for r in rows}
    allowed = {r['sample_id']:r['split'] for r in rows}
    labels = {}
    for split in splits:
        for r in read_jsonl(OUT/fold/('labels_'+split+'.jsonl')):
            if r['sample_id'] in allowed:
                assert r['split'] == allowed[r['sample_id']]
                labels[r['sample_id']] = r
    assert labels.keys() == allowed.keys()
    return labels


def label_arrays(record):
    d = ds.label_arrays(record)
    d.update(target_xyz=np.asarray(record['target_xyz'], np.float32),
             target_valid=np.asarray(record['target_valid'], bool),
             common_localization=np.asarray(record['common_localization'], bool))
    return d


class Dataset:
    def __init__(self, rows, fold, variant, labels=None):
        self.rows, self.fold, self.variant, self.labels = rows, fold, variant, labels
        self.spec = VARIANTS[variant]
        if labels is not None:
            assert all(r['split'] in ['train','val'] and labels[r['sample_id']]['split']==r['split'] for r in rows)

    def usable_indices(self):
        audit = fi.audit_table(self.fold)
        return np.asarray([i for i,r in enumerate(self.rows) if audit[r['sample_id']][self.spec['sampler']+'_usable']], dtype=np.int64)

    def batch(self, indices, device):
        chosen = [self.rows[int(i)] for i in indices]
        items = []
        for row in chosen:
            sid = row['sample_id']
            c = fi.cached(self.fold, sid)
            a = ds.arrays(row['cache_path'])
            x = {k:a[k].copy() for k in ['K','RT','image_hw','depth_m','depth_valid']}
            x.update({k:c[k] for k in CONDITION_KEYS})
            x['scene_scale_m'] = c['scene_scale_m']
            x['semantic'] = ss.store('siglip2', sid)['semantic']
            x['query_xyz_m'] = c[self.spec['sampler']+'_points']
            x['query_mask'] = c[self.spec['sampler']+'_mask']
            assert x['query_mask'].any(), 'Input failure must be an explicit abstention'
            items.append(x)
        maximum = max(len(x['query_mask']) for x in items)
        for x in items:
            n = len(x['query_mask'])
            x['query_xyz_m'] = np.pad(x['query_xyz_m'], ((0,maximum-n),(0,0)))
            x['query_mask'] = np.pad(x['query_mask'], (0,maximum-n), constant_values=False)
        tensors = {k:torch.from_numpy(np.stack([x[k] for x in items])).to(device) for k in items[0]}
        labels = None
        if self.labels is not None:
            lab = [label_arrays(self.labels[r['sample_id']]) for r in chosen]
            labels = {k:torch.from_numpy(np.stack([r[k] for r in lab])).to(device) for k in lab[0]}
            # One detached geometry target shared by both scorers; never derived
            # from attention masks, scores, or model parameters.
            labels.update(legacy_geometry(tensors))
            assert torch.equal(labels['legacy_valid'].any(1), tensors['query_mask'])
        if self.spec['scorer'] == 'new':
            tensors.pop('depth_m'); tensors.pop('depth_valid')
        assert not {'target_xyz','uv','inout','common_localization'} & set(tensors)
        return tensors, labels, [r['sample_id'] for r in chosen]


@torch.no_grad()
def targets(labels, cache, supervision):
    common = labels['common_localization'].bool()
    q2, possible2 = target_distribution(labels['legacy_uv'], labels['legacy_delta'], labels['legacy_valid'],
                labels['uv'], labels['location_valid'] & common[:,None], .01, .05, .2)
    good = common & possible2
    if supervision == '2d':
        return q2 * good[:,None], good
    assert supervision == '3d'
    return target_3d(cache['query_xyz_m'], cache['query_mask'], labels['target_xyz'],
                     good & labels['target_valid'], cache['scene_scale_m'], .05)


def loss(prediction, labels, cache, supervision):
    q, good = targets(labels, cache, supervision)
    floor = 1e-12 if supervision == '2d' else 1e-30
    each = (q * (q.clamp_min(floor).log()-prediction['log_probabilities'])).sum(-1)
    kl = each[good].mean() if good.any() else prediction['log_probabilities'].sum()*0.
    mask = labels['inout_valid'].bool()
    bce = F.binary_cross_entropy(prediction['inout_probability'][mask].clamp(1e-6,1-1e-6),
                                 labels['inout'][mask].float()) if mask.any() else kl*0.
    return 10*kl+bce, dict(kl=kl.detach(), inout_bce=bce.detach(), spatial_samples=int(good.sum()),
        inout_views=int(mask.sum()), supervised_samples=int((good|mask.any(-1)).sum()))


def run_epoch(model, data, order, optimizer=None):
    model.train(optimizer is not None)
    totals = dict(kl_sum=0., bce_sum=0., spatial_samples=0, inout_views=0, supervised_samples=0, samples=0, skipped_batches=0)
    for start in range(0, len(order), 8):
        indices = order[start:start+8]
        x, y, _ = data.batch(indices, 'cuda')
        with torch.set_grad_enabled(optimizer is not None):
            p = model(x)
            value, detail = loss(p, y, x, data.spec['supervision'])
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
        totals['kl_sum'] += float(detail['kl'])*detail['spatial_samples']
        totals['bce_sum'] += float(detail['inout_bce'])*detail['inout_views']
        for k in ['spatial_samples','inout_views','supervised_samples']:
            totals[k] += detail[k]
        totals['samples'] += len(indices)
    totals['kl'] = totals.pop('kl_sum')/max(1,totals['spatial_samples'])
    totals['inout_bce'] = totals.pop('bce_sum')/max(1,totals['inout_views'])
    totals['loss'] = 10*totals['kl']+totals['inout_bce']
    totals['input_samples'] = len(data.rows)
    totals['input_abstentions'] = len(data.rows)-len(order)
    return totals


def preflight():
    fi.verify(deep=True)
    # Synthetic geometry/loss edge cases and real examples are both required.
    import importlib.util
    spec = importlib.util.spec_from_file_location('factorial_tests', fi.ROOT/'src/tests/test_mvgt_factorial.py')
    tests = importlib.util.module_from_spec(spec); spec.loader.exec_module(tests); tests.run()
    report = []; initial_hashes = {}; target_hashes = {}
    for fold in FOLDS:
        rows = [r for r in ds.rows_for(fold) if r['split']=='train']
        labels = supervision_labels(fold, rows); audit = fi.audit_table(fold)
        usable = [r for r in rows if audit[r['sample_id']]['ray_usable'] and audit[r['sample_id']]['wse_usable']
                  and labels[r['sample_id']]['common_localization']]
        chosen = [min((r for r in usable if r['scene']==s), key=lambda r:audit[r['sample_id']]['wse_selected'])
                   for s in FOLDS if s!=fold]
        chosen.append(max(usable, key=lambda r:audit[r['sample_id']]['wse_selected']))
        # Fill to the real training batch size, including BCE-only cases when present.
        bce = [r for r in rows if not labels[r['sample_id']]['common_localization']
               and audit[r['sample_id']]['ray_usable'] and audit[r['sample_id']]['wse_usable']]
        chosen += bce[:2]
        chosen += [r for r in usable if r not in chosen][:8-len(chosen)]
        assert len(chosen) == 8
        for variant,specification in VARIANTS.items():
            data = Dataset(chosen, fold, variant, labels)
            x, y, ids = data.batch(range(8), 'cuda')
            assert x['semantic'].shape[1:] == (6,1152,24,32)
            assert torch.isfinite(x['semantic']).all()
            again, _, _ = data.batch(range(8), 'cuda')
            assert torch.equal(x['query_xyz_m'],again['query_xyz_m']) and torch.equal(x['query_mask'],again['query_mask'])
            del again
            q, good = targets(y,x,specification['supervision'])
            token = hashlib.sha256(q.cpu().numpy().tobytes()).hexdigest()
            key = (fold,specification['supervision'],specification['sampler'])
            if key in target_hashes:
                assert target_hashes[key] == token, 'Scorer changed q'
            target_hashes[key] = token
            _, other_good = targets(y,x,'3d' if specification['supervision']=='2d' else '2d')
            assert torch.equal(good,other_good)
            for seed in [42,43]:
                model,args,source = build_model(specification['scorer'], seed)
                key = (specification['scorer'],seed)
                ih = w1.state_hash(model)
                if key in initial_hashes:
                    assert initial_hashes[key] == ih
                initial_hashes[key] = ih
                if seed==43:
                    assert ih != initial_hashes[(specification['scorer'],42)]
                del model
            model,args,source = build_model(specification['scorer'],42)
            model = model.cuda()
            optimizer = torch.optim.Adam(model.parameters(),lr=1e-4)
            torch.cuda.reset_peak_memory_stats()
            with torch.no_grad():
                prediction = model(x)
                before = float(loss(prediction,y,x,specification['supervision'])[0])
                assert (prediction['probabilities'][~x['query_mask']]==0).all()
                torch.testing.assert_close(prediction['probabilities'].sum(-1),torch.ones(8,device='cuda'))
                single,_,_ = data.batch([0],'cuda')
                torch.testing.assert_close(model(single)['gaze_xyz_m'][0],prediction['gaze_xyz_m'][0],rtol=1e-4,atol=1e-4)
            del prediction,single
            for _ in range(8):
                optimizer.zero_grad(set_to_none=True)
                value,_ = loss(model(x),y,x,specification['supervision'])
                assert torch.isfinite(value);value.backward()
                assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
                optimizer.step()
            with torch.no_grad():
                after = float(loss(model(x),y,x,specification['supervision'])[0])
            assert after < before, (fold,variant,before,after)
            # State/optimizer/RNG round-trip is checked on a real optimization step.
            import copy
            state = copy.deepcopy(model.state_dict()); opt = copy.deepcopy(optimizer.state_dict())
            rng = torch.get_rng_state(); cuda_rng = torch.cuda.get_rng_state_all()
            def step():
                optimizer.zero_grad(set_to_none=True)
                value,_ = loss(model(x),y,x,specification['supervision']);value.backward();optimizer.step()
            step(); expected = w1.state_hash(model)
            model.load_state_dict(state);optimizer.load_state_dict(opt)
            torch.set_rng_state(rng);torch.cuda.set_rng_state_all(cuda_rng);step()
            assert w1.state_hash(model)==expected
            report.append(dict(fold=fold,variant=variant,samples=ids,before=before,after=after,
                peak_gpu_gb=torch.cuda.max_memory_allocated()/1e9,common_localization_samples=int(good.sum()),
                q_sha256=token,checkpoint_resume_exact=True))
            print('FACTORIAL_PREFLIGHT',fold,variant,before,after,flush=True)
            del model,optimizer,state,opt,x,y,q;torch.cuda.empty_cache()
    atomic_json(OUT/'preflight.json',dict(status='passed',results=report,
        source_sha256=file_hash(OUT/'source_hashes.json'),protocol_sha256=file_hash(OUT/'protocol.json'),
        initial_states={str(k):v for k,v in initial_hashes.items()},common_target_independent_of_scorer=True))


def train(fold, variant, seed):
    fi.verify(fold)
    pre = json.loads((OUT/'preflight.json').read_text())
    assert pre['status']=='passed' and pre['protocol_sha256']==file_hash(OUT/'protocol.json')
    d = run_dir(fold,variant,seed); d.mkdir(parents=True,exist_ok=True)
    if (d/'run.json').exists() and json.loads((d/'run.json').read_text())['status']=='complete':
        return
    spec = VARIANTS[variant];rows=ds.rows_for(fold)
    tr=[r for r in rows if r['split']=='train'];va=[r for r in rows if r['split']=='val']
    td=Dataset(tr,fold,variant,supervision_labels(fold,tr));vd=Dataset(va,fold,variant,supervision_labels(fold,va))
    ti,vi=td.usable_indices(),vd.usable_indices();assert len(ti) and len(vi)
    model,args,source=build_model(spec['scorer'],seed);ih=w1.state_hash(model)
    seed_everything(seed);model=model.cuda()
    optimizer=torch.optim.Adam(model.parameters(),lr=1e-4)
    ph=file_hash(OUT/'protocol.json')
    atomic_json(d/'config.json',dict(fold=fold,variant=variant,seed=seed,factors=spec,policy=fi.POLICY,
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
        history.append(entry);print('FACTORIAL_EPOCH',fold,variant,seed,json.dumps(entry),flush=True)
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
    fi.verify(fold);d=run_dir(fold,variant,seed);out=d/'evaluation';out.mkdir(parents=True,exist_ok=True)
    assert json.loads((d/'run.json').read_text())['status']=='complete'
    c=torch.load(d/'best.pt',map_location='cpu',weights_only=True)
    assert c['protocol_sha256']==file_hash(OUT/'protocol.json')
    model,_,_=build_model(VARIANTS[variant]['scorer'],seed);assert w1.state_hash(model)==c['initial_state_sha256']
    model.load_state_dict(c['state_dict']);model=model.cuda().eval()
    rows=[r for r in ds.rows_for(fold) if r['split']=='test'];data=Dataset(rows,fold,variant)
    active=data.usable_indices();active_set=set(active.tolist())
    labels2=ds.train_labels();labels3={r['sample_id']:r for r in read_jsonl(ds.V2/'evaluation_only.jsonl')}
    predictions={m:{} for m in ['global_mean','argmax']};diagnostics=[]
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
            geometry=dict(x)
            for key in ['depth_m','depth_valid']:
                if key not in geometry:
                    geometry[key]=torch.from_numpy(np.stack([ds.arrays(rows[k]['cache_path'])[key] for k in idx])).cuda()
            y.update(legacy_geometry(geometry))
            eval_q={method:targets(y,x,method) for method in ['2d','3d']}
            for j,k in enumerate(idx):
                row=rows[k];sid=row['sample_id'];l=labels2[sid]
                target=ds.valid_point(labels3.get(sid,{}).get('target_3d',{}))
                gt_eye=ds.valid_point(labels3.get(sid,{}).get('eye_3d',{}))
                mask=x['query_mask'][j].cpu().numpy();points=x['query_xyz_m'][j].cpu().numpy()[mask]
                probs=p['probabilities'][j].cpu().numpy()[mask]
                fi.npz(probdir/(sid.replace('/','__')+'.npz'),points=points,probabilities=probs,
                    q_2d=eval_q['2d'][0][j].cpu().numpy()[mask],q_3d=eval_q['3d'][0][j].cpu().numpy()[mask],
                    q_valid=eval_q['2d'][1][j].cpu().numpy())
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
                        estimated_eye_xyz=eye.tolist(),views=views,candidate_count=len(points))
    failures=[]
    for i,row in enumerate(rows):
        if i in active_set:continue
        a=fi.audit_table(fold)[row['sample_id']]
        failures.append(dict(sample_id=row['sample_id'],status='abstained',gaze_xyz=None,views=[],
            reason=a.get('reason') or a.get(VARIANTS[variant]['sampler']+'_reason'),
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
    print('FACTORIAL_EVALUATED',fold,variant,seed,metrics['global_mean']['distance_3d']['mean'],flush=True)


def aggregate():
    import csv
    keys=['distance_3d','distance_2d_normalized','angle_degrees_using_evaluation_gt_eye','inout_ap']
    records={};reports={};common={}
    for fold in FOLDS:
        common[fold]=None
        for variant in VARIANTS:
            for seed in [42,43]:
                out=run_dir(fold,variant,seed)/'evaluation'
                reports[fold,variant,seed]=json.loads((out/'metrics.json').read_text())
                rows=read_jsonl(out/'predictions_global_mean.jsonl');records[fold,variant,seed]=rows
                ids={r['sample_id'] for r in rows if r['status']=='predicted'}
                common[fold]=ids if common[fold] is None else common[fold]&ids
    value=lambda m,k:m[k] if k=='inout_ap' else m[k]['mean']
    table=[];seed_values={};common_seed_values={};argmax=[]
    for variant,spec in VARIANTS.items():
        for seed in [42,43]:
            seed_values[variant,seed]={k:float(np.mean([value(reports[f,variant,seed]['metrics']['global_mean'],k) for f in FOLDS])) for k in keys}
            cm=[metrics_for([r for r in records[f,variant,seed] if r['sample_id'] in common[f]],'cm') for f in FOLDS]
            common_seed_values[variant,seed]={k:float(np.mean([value(m,k) for m in cm])) for k in keys}
            argmax.append(dict(variant=variant,seed=seed,**{k:float(np.mean([value(reports[f,variant,seed]['metrics']['argmax'],k) for f in FOLDS])) for k in keys}))
        entry=dict(variant=variant,**spec)
        for k in keys:
            vals=[seed_values[variant,s][k] for s in [42,43]]
            entry[k+'_mean']=float(np.mean(vals));entry[k+'_std_population']=float(np.std(vals))
            entry[k+'_common_mean']=float(np.mean([common_seed_values[variant,s][k] for s in [42,43]]))
        entry['abstentions_per_seed']=sum(reports[f,variant,42]['input_abstentions'] for f in FOLDS)
        entry['rejection_rate']=entry['abstentions_per_seed']/2150
        table.append(entry)
    # Paired factor contrasts and interactions on identical successful test IDs.
    levels={'supervision':['2d','3d'],'scorer':['old','new'],'sampler':['ray','wse']}
    effects=[]
    for count in [1,2,3]:
        for factors in itertools.combinations(levels,count):
            vals=[]
            for seed in [42,43]:
                contrast=0.
                for variant,spec in VARIANTS.items():
                    sign=np.prod([1 if spec[f]==levels[f][1] else -1 for f in factors])
                    contrast+=sign*common_seed_values[variant,seed]['distance_3d']
                vals.append(float(contrast/(2**(3-count))))
            effects.append(dict(factors=list(factors),seed42=vals[0],seed43=vals[1],mean=float(np.mean(vals)),
                interpretation='paired difference; higher-order rows are difference-of-differences; negative 3D is better for positive level'))
    result=dict(status='complete',table=table,argmax=argmax,factor_effects_common_success=effects,
        seed_metrics={str(k):v for k,v in seed_values.items()},common_seed_metrics={str(k):v for k,v in common_seed_values.items()},
        common_ids={f:sorted(v) for f,v in common.items()},
        limitation='Two seeds, exploratory; no statistical-significance claim. Primary metrics conditional on successful input; report common support and rejection rate.')
    atomic_json(OUT/'summary.json',result)
    with (OUT/'table.csv').open('w') as fp:
        writer=csv.DictWriter(fp,fieldnames=list(table[0]));writer.writeheader();writer.writerows(table)
    lines=['# MVGT 8 组双 seed','', '原来的当前六视角图；圆锥；纯头框眼点；固定候选。四折宏平均，±为两个 seed 的总体标准差。','',
        '|组|监督|打分器|选点|3D cm ↓|共同样本 3D cm ↓|拒绝率|','|---|---|---|---|---:|---:|---:|']
    for r in table:
        lines.append(f'|{r["variant"]}|{r["supervision"]}|{r["scorer"]}|{r["sampler"]}|{r["distance_3d_mean"]:.4f} ± {r["distance_3d_std_population"]:.4f}|{r["distance_3d_common_mean"]:.4f}|{r["rejection_rate"]:.2%}|')
    lines+=['','完整结果和因素交互见 summary.json；argmax 仅重解码，不选择测试集最优输出。双 seed 不宣称统计显著。']
    (OUT/'report.md').write_text('\n'.join(lines)+'\n')


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['preflight','task','aggregate'])
    p.add_argument('--fold',choices=FOLDS);p.add_argument('--variant',choices=VARIANTS);p.add_argument('--seed',type=int,choices=[42,43],default=42)
    a=p.parse_args()
    if a.stage=='preflight':preflight()
    elif a.stage=='aggregate':aggregate()
    else:
        if not a.fold or not a.variant:p.error('--fold and --variant required')
        d=run_dir(a.fold,a.variant,a.seed);d.mkdir(parents=True,exist_ok=True)
        with (d/'task.lock').open('w') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            train(a.fold,a.variant,a.seed);evaluate(a.fold,a.variant,a.seed)


if __name__=='__main__':main()
