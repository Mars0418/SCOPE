"""F09–F12: change only candidate supervision, preserving frozen F01–F08."""
import argparse
import fcntl
import hashlib
import json
import random
import shutil
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from cvgte import factorial_inputs as fi, factorial_train as ft
from cvgte import direction_swap_experiment as ds, semantic_study as ss, w_series as w1
from cvgte.model import camera_project
from cvgte.uniform_decode import gt2d_distribution, decode_prediction
from cvgte.training import atomic_json, read_jsonl, file_hash, seed_everything
from cvgte.evaluation import metrics_for

OUT = fi.ROOT / 'outputs/mvgt_pure2d_v1'
FOLDS = fi.FOLDS
VARIANTS = {f'F{i+9:02}': dict(supervision='pure_gt2d', scorer=m, sampler=p)
            for i,(m,p) in enumerate((m,p) for m in ['old','new'] for p in ['ray','wse'])}
PARENTS = {f'F{i+9:02}': f'F{i+5:02}' for i in range(4)}
POLICY = dict(variants=VARIANTS, training_seeds=[42,43], folds=list(FOLDS), formal_runs=32,
    parent_output=str(fi.OUT), parent_variants=PARENTS,
    unchanged='same input caches, scorers, candidate masks, initialization, shuffle, optimizer, BCE and decoding',
    target='per-view softmax(-squared normalized UV error / .01), then average valid views; no ROI or surface factor',
    target_geometry='camera K/RT/image size and fixed candidate mask only; independent of sensed depth and scorer outputs',
    matched_sample_policy='inherit original GT3D localization eligibility as fixed audit metadata, otherwise BCE only',
    depth_scope='fixed candidate domain and inherited sample eligibility retain parent depth support; old scorer still uses depth',
    model_selection='own validation 10*KL+BCE; no test-label selection',
    new_occlusion_prior=False, surface_jitter=False, concurrent_gpu_limit=None)

build_model = ft.build_model
supervision_labels = ft.supervision_labels
label_arrays = ft.label_arrays


def run_dir(fold, variant, seed):
    return OUT/fold/f'seed{seed}'/variant


def sources():
    return {str(p.relative_to(fi.ROOT)): file_hash(p)
            for p in sorted(Path(__file__).parent.glob('*.py'))}


def freeze():
    fi.verify()
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = dict(policy=POLICY, sources=sources(),
        parent_protocol_sha256=file_hash(fi.OUT/'protocol.json'),
        parent_preflight_sha256=file_hash(fi.OUT/'preflight.json'),
        prepared_sha256={f:file_hash(fi.OUT/f/'prepared.json') for f in FOLDS})
    path=OUT/'protocol.json'
    if path.exists():
        assert json.loads(path.read_text())==protocol, 'Pure2D protocol/source changed after freeze'
    else:
        for rel in protocol['sources']:
            dest=OUT/'source_snapshot'/rel;dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(fi.ROOT/rel,dest)
        atomic_json(path,protocol)


def verify(fold=None, require_audit=True):
    fi.verify(fold)
    p=json.loads((OUT/'protocol.json').read_text())
    assert p['policy']==POLICY and p['sources']==sources()
    assert p['parent_protocol_sha256']==file_hash(fi.OUT/'protocol.json')
    assert p['parent_preflight_sha256']==file_hash(fi.OUT/'preflight.json')
    for f in ([fold] if fold else FOLDS):
        assert p['prepared_sha256'][f]==file_hash(fi.OUT/f/'prepared.json')
        if require_audit:
            audit=json.loads((OUT/f/'supervision_audit.json').read_text())
            assert audit['status']=='passed' and audit['protocol_sha256']==file_hash(OUT/'protocol.json')
            assert audit['eligibility_sha256']==file_hash(OUT/f/'eligibility.jsonl')
    return p


@lru_cache(maxsize=4)
def eligibility(fold):
    return {r['sample_id']:r for r in read_jsonl(OUT/fold/'eligibility.jsonl')}


class Dataset:
    """Delegate inputs to the exact parent loader; never use its target path."""
    def __init__(self, rows, fold, variant, labels=None):
        self.rows,self.fold,self.variant,self.labels=rows,fold,variant,labels
        self.spec=VARIANTS[variant]
        self.inputs=ft.Dataset(rows,fold,PARENTS[variant],labels=None)
        if labels is not None:
            assert all(r['split'] in ['train','val'] and labels[r['sample_id']]['split']==r['split'] for r in rows)

    def usable_indices(self):
        return self.inputs.usable_indices()

    def batch(self, indices, device):
        x,_,ids=self.inputs.batch(indices,device)
        y=None
        if self.labels is not None:
            lab=[label_arrays(self.labels[sid]) for sid in ids]
            y={k:torch.from_numpy(np.stack([r[k] for r in lab])).to(device) for k in lab[0]}
            y['paired_localization']=torch.tensor(
                [eligibility(self.fold)[sid][self.spec['sampler']+'_parent_good'] for sid in ids],
                dtype=torch.bool,device=device)
        return x,y,ids


@torch.no_grad()
def targets(labels, cache, supervision='pure_gt2d'):
    assert supervision=='pure_gt2d'
    # Do not read model predictions, sensed depth, scene scale, or GT XYZ here.
    uv,_,valid=camera_project(cache['query_xyz_m'].float(),cache['K'],cache['RT'],cache['image_hw'])
    valid=valid & torch.isfinite(uv).all(-1) & cache['query_mask'][:,None,:]
    uv=torch.nan_to_num(uv,nan=-10.,posinf=10.,neginf=-10.)
    common=labels['common_localization'].bool()
    label=dict(uv=labels['uv'],location_valid=labels['location_valid'] & common[:,None])
    q,possible=gt2d_distribution(dict(uv=uv,projection_valid=valid,valid=valid),label,.01)
    paired=labels.get('paired_localization',common)
    if 'paired_localization' in labels and (paired & ~possible).any():
        raise ValueError('Pure 2D projection lost a parent-supervised sample')
    good=common & possible & paired
    return q*good[:,None],good


def loss(prediction, labels, cache, supervision='pure_gt2d'):
    q,good=targets(labels,cache,supervision)
    each=(q*(q.clamp_min(1e-12).log()-prediction['log_probabilities'])).sum(-1)
    kl=each[good].mean() if good.any() else prediction['log_probabilities'].sum()*0.
    mask=labels['inout_valid'].bool()
    bce=F.binary_cross_entropy(prediction['inout_probability'][mask].clamp(1e-6,1-1e-6),
        labels['inout'][mask].float()) if mask.any() else kl*0.
    return 10*kl+bce,dict(kl=kl.detach(),inout_bce=bce.detach(),spatial_samples=int(good.sum()),
        inout_views=int(mask.sum()),supervised_samples=int((good|mask.any(-1)).sum()))


def audit():
    """Export exact parent eligibility using the original target implementation."""
    verify(require_audit=False)
    checked_features=set()
    torch.set_num_threads(2)
    for fold in FOLDS:
        rows=[r for r in ds.rows_for(fold) if r['split'] in ['train','val']]
        labels=supervision_labels(fold,rows);inputs=fi.audit_table(fold)
        counts={s:{p:dict(input=0,parent=0,pure_raw=0,excluded_to_match=0)
                   for p in ['ray','wse']} for s in ['train','val']}
        records=[]
        for i,row in enumerate(rows):
            sid=row['sample_id'];l=labels[sid];record=dict(sample_id=sid,split=row['split'])
            usable=any(inputs[sid][s+'_usable'] for s in ['ray','wse'])
            if usable:
                c=fi.cached(fold,sid)
                with np.load(row['cache_path']) as z:
                    a={k:z[k] for k in ['K','RT','image_hw','depth_m','depth_valid']}
                # All-finite full maps imply all-finite bilinear sampled features.
                # This makes one-channel zero semantic exactly equivalent for
                # legacy_geometry validity, without a 1152-channel grid_sample.
                if sid not in checked_features:
                    assert np.isfinite(ss.store('siglip2',sid)['semantic']).all(), sid
                    checked_features.add(sid)
                a['semantic']=np.zeros((6,1,1,1),np.float32)
                a['scene_scale_m']=c['scene_scale_m']
            for sampler in ['ray','wse']:
                total=counts[row['split']][sampler]
                parent_good=pure_good=False
                if inputs[sid][sampler+'_usable']:
                    total['input']+=1
                    x={k:torch.from_numpy(np.asarray(v)[None]) for k,v in a.items()}
                    x.update(query_xyz_m=torch.from_numpy(c[sampler+'_points'][None]),
                             query_mask=torch.from_numpy(c[sampler+'_mask'][None]))
                    y={k:torch.from_numpy(np.asarray(v)[None]) for k,v in label_arrays(l).items()}
                    old=dict(y,**ft.legacy_geometry(x))
                    assert torch.equal(old['legacy_valid'].any(1),x['query_mask'])
                    _,pg=ft.targets(old,x,'3d')
                    # Raw eligibility is allowed to exceed the parent's; export
                    # parent's exact mask so only the objective changes in F09–12.
                    uv,_,pv=camera_project(x['query_xyz_m'],x['K'],x['RT'],x['image_hw'])
                    pv=pv & x['query_mask'][:,None,:]
                    _,g=gt2d_distribution(dict(uv=uv,valid=pv,projection_valid=pv),
                        dict(uv=y['uv'],location_valid=y['location_valid']&y['common_localization'][:,None]),.01)
                    parent_good=bool(pg.item());pure_good=bool(g.item())
                    assert not parent_good or pure_good,(fold,sid,sampler)
                    total['parent']+=parent_good;total['pure_raw']+=pure_good
                    total['excluded_to_match']+=pure_good and not parent_good
                record[sampler+'_parent_good']=parent_good
                record[sampler+'_pure_raw_good']=pure_good
            records.append(record)
            if i%100==0:print('PURE2D_AUDIT',fold,i,len(rows),flush=True)
        dest=OUT/fold;dest.mkdir(parents=True,exist_ok=True)
        w1.jsonl(dest/'eligibility.jsonl',records)
        atomic_json(dest/'supervision_audit.json',dict(status='passed',fold=fold,counts=counts,
            protocol_sha256=file_hash(OUT/'protocol.json'),eligibility_sha256=file_hash(dest/'eligibility.jsonl'),
            actual_localization_matches_parent=True,all_used_semantic_maps_finite=True))
        print('PURE2D_AUDIT_COMPLETE',fold,json.dumps(counts),flush=True)


def preflight(device='cuda'):
    verify()
    from experiments.mvgt_pure2d_v1.tests import run
    run()
    torch.set_num_threads(2)
    parent=json.loads((fi.OUT/'preflight.json').read_text())
    report=[];target_hashes={}
    for fold in FOLDS:
        rows=[r for r in ds.rows_for(fold) if r['split']=='train']
        labels=supervision_labels(fold,rows);audit_input=fi.audit_table(fold)
        usable=[r for r in rows if audit_input[r['sample_id']]['ray_usable'] and audit_input[r['sample_id']]['wse_usable']]
        spatial=[r for r in usable if eligibility(fold)[r['sample_id']]['wse_parent_good']]
        chosen=[min((r for r in spatial if r['scene']==s),key=lambda r:audit_input[r['sample_id']]['wse_selected'])
                for s in FOLDS if s!=fold]
        largest=max(spatial,key=lambda r:audit_input[r['sample_id']]['wse_selected'])
        if largest not in chosen:chosen.append(largest)
        chosen += [r for r in usable if not labels[r['sample_id']]['common_localization'] and r not in chosen][:2]
        chosen += [r for r in spatial if r not in chosen][:8-len(chosen)]
        assert len(chosen)==8
        for variant,spec in VARIANTS.items():
            data=Dataset(chosen,fold,variant,labels);x,y,ids=data.batch(range(8),device)
            q,good=targets(y,x)
            old_x,old_y,_=ft.Dataset(chosen,fold,PARENTS[variant],labels).batch(range(8),device)
            assert x.keys()==old_x.keys()
            for k in x:assert torch.equal(x[k],old_x[k]),k
            _,old_good=ft.targets(old_y,old_x,'3d')
            assert torch.equal(good,old_good)
            changed=dict(x,depth_m=torch.full((1,),float('nan'),device=device),
                depth_valid=torch.zeros(1,device=device),scene_scale_m=torch.ones_like(x['scene_scale_m'])*999)
            torch.testing.assert_close(q,targets(dict(y,target_xyz=y['target_xyz']+999),changed)[0],rtol=0,atol=0)
            digest=hashlib.sha256(q.cpu().numpy().tobytes()).hexdigest();key=(fold,spec['sampler'])
            if key in target_hashes:assert target_hashes[key]==digest
            target_hashes[key]=digest
            for seed in [42,43]:
                model,args,source=build_model(spec['scorer'],seed)
                assert w1.state_hash(model)==parent['initial_states'][str((spec['scorer'],seed))]
            del old_x,old_y,model
            model,_,_=build_model(spec['scorer'],42);model=model.to(device)
            optimizer=torch.optim.Adam(model.parameters(),lr=1e-4)
            if device=='cuda':torch.cuda.reset_peak_memory_stats()
            with torch.no_grad():
                p=model(x);before=float(loss(p,y,x)[0])
                assert (p['probabilities'][~x['query_mask']]==0).all()
                torch.testing.assert_close(p['probabilities'].sum(-1),torch.ones(8,device=device))
            del p
            for _ in range(8):
                optimizer.zero_grad(set_to_none=True);value,_=loss(model(x),y,x)
                assert torch.isfinite(value);value.backward()
                assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
                optimizer.step()
            with torch.no_grad():after=float(loss(model(x),y,x)[0])
            assert after<before,(fold,variant,before,after)
            report.append(dict(fold=fold,variant=variant,before=before,after=after,samples=ids,
                spatial_samples=int(good.sum()),q_sha256=digest,identical_inputs=True,identical_sample_gate=True,
                peak_gpu_gb=torch.cuda.max_memory_allocated()/1e9 if device=='cuda' else None))
            print('PURE2D_PREFLIGHT',fold,variant,before,after,flush=True)
            del model,optimizer,x,y,q
            if device=='cuda':torch.cuda.empty_cache()
    atomic_json(OUT/('preflight.json' if device=='cuda' else 'cpu_preflight.json'),
        dict(status='passed',device=device,results=report,protocol_sha256=file_hash(OUT/'protocol.json')))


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


def train(fold, variant, seed):
    verify(fold)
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
    atomic_json(d/'config.json',dict(fold=fold,variant=variant,seed=seed,factors=spec,policy=POLICY,
        initial_state_sha256=ih,model_arguments=args,init=source,protocol_sha256=ph,
        prepared_sha256=file_hash(fi.OUT/fold/'prepared.json')))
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
        history.append(entry);print('PURE2D_EPOCH',fold,variant,seed,json.dumps(entry),flush=True)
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
    verify(fold);d=run_dir(fold,variant,seed);out=d/'evaluation';out.mkdir(parents=True,exist_ok=True)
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
            eval_q={'pure_gt2d':targets(y,x)}
            for j,k in enumerate(idx):
                row=rows[k];sid=row['sample_id'];l=labels2[sid]
                target=ds.valid_point(labels3.get(sid,{}).get('target_3d',{}))
                gt_eye=ds.valid_point(labels3.get(sid,{}).get('eye_3d',{}))
                mask=x['query_mask'][j].cpu().numpy();points=x['query_xyz_m'][j].cpu().numpy()[mask]
                probs=p['probabilities'][j].cpu().numpy()[mask]
                fi.npz(probdir/(sid.replace('/','__')+'.npz'),points=points,probabilities=probs,
                    q_pure_gt2d=eval_q['pure_gt2d'][0][j].cpu().numpy()[mask],
                    q_valid=eval_q['pure_gt2d'][1][j].cpu().numpy())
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
    print('PURE2D_EVALUATED',fold,variant,seed,metrics['global_mean']['distance_3d']['mean'],flush=True)


def aggregate():
    """Report all 12 cells, plus matched supervision contrasts for each seed."""
    import csv
    verify()
    variants=dict(fi.VARIANTS,**VARIANTS)
    keys=['distance_3d','distance_2d_normalized','angle_degrees_using_evaluation_gt_eye','inout_ap']
    reports={};records={};common={}
    for fold in FOLDS:
        common[fold]=None
        for variant in variants:
            for seed in [42,43]:
                directory=(run_dir if variant in VARIANTS else ft.run_dir)(fold,variant,seed)/'evaluation'
                report=json.loads((directory/'metrics.json').read_text());assert report['status']=='complete'
                expected=file_hash((OUT if variant in VARIANTS else fi.OUT)/'protocol.json')
                assert report['protocol_sha256']==expected
                reports[fold,variant,seed]=report
                rows=read_jsonl(directory/'predictions_global_mean.jsonl');records[fold,variant,seed]=rows
                ids={r['sample_id'] for r in rows if r['status']=='predicted'}
                common[fold]=ids if common[fold] is None else common[fold]&ids
    value=lambda m,k:m[k] if k=='inout_ap' else m[k]['mean']
    metrics={};cm_metrics={};table=[];argmax=[];fold_rows=[]
    for variant,spec in variants.items():
        for seed in [42,43]:
            cm=[]
            for fold in FOLDS:
                main=reports[fold,variant,seed]['metrics']['global_mean']
                shared=metrics_for([r for r in records[fold,variant,seed] if r['sample_id'] in common[fold]],'cm')
                cm.append(shared)
                fold_rows.append(dict(variant=variant,fold=fold,seed=seed,
                    **{k:value(main,k) for k in keys},**{k+'_common':value(shared,k) for k in keys}))
            metrics[variant,seed]={k:float(np.mean([value(reports[f,variant,seed]['metrics']['global_mean'],k) for f in FOLDS])) for k in keys}
            cm_metrics[variant,seed]={k:float(np.mean([value(m,k) for m in cm])) for k in keys}
            argmax.append(dict(variant=variant,seed=seed,**{k:float(np.mean([
                value(reports[f,variant,seed]['metrics']['argmax'],k) for f in FOLDS])) for k in keys}))
        entry=dict(variant=variant,**spec)
        if entry['supervision']=='2d':entry['supervision']='legacy_roi_surface'
        for k in keys:
            vals=[metrics[variant,s][k] for s in [42,43]]
            cv=[cm_metrics[variant,s][k] for s in [42,43]]
            entry[k+'_mean']=float(np.mean(vals));entry[k+'_std_population']=float(np.std(vals))
            entry[k+'_common_mean']=float(np.mean(cv));entry[k+'_common_std_population']=float(np.std(cv))
        rejected=[sum(reports[f,variant,s]['input_abstentions'] for f in FOLDS) for s in [42,43]]
        assert rejected[0]==rejected[1]
        entry['abstentions_per_seed']=rejected[0]
        entry['rejection_rate']=rejected[0]/sum(reports[f,variant,42]['test_samples'] for f in FOLDS)
        table.append(entry)
    pairs=[]
    for i,new in enumerate(VARIANTS):
        for base in [f'F{i+1:02}',f'F{i+5:02}']:
            for seed in [42,43]:
                pairs.append(dict(variant=new,baseline=base,seed=seed,
                    **{k+'_common_delta':cm_metrics[new,seed][k]-cm_metrics[base,seed][k] for k in keys}))
    atomic_json(OUT/'summary.json',dict(status='complete',table=table,argmax=argmax,fold_metrics=fold_rows,
        paired_supervision_deltas=pairs,common_ids={f:sorted(v) for f,v in common.items()},
        seed_metrics={str(k):v for k,v in metrics.items()},common_seed_metrics={str(k):v for k,v in cm_metrics.items()},
        limitation='Two seeds; exploratory. Per-seed four-fold macro mean, then population SD across seeds. No significance claim.',
        supervision_audits={f:json.loads((OUT/f/'supervision_audit.json').read_text()) for f in FOLDS}))
    for name,rows in [('table',table),('paired_supervision_deltas',pairs),('fold_metrics',fold_rows)]:
        with (OUT/(name+'.csv')).open('w') as fp:
            writer=csv.DictWriter(fp,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    lines=['# MVGT 12组监督对照','',
        '每组双 seed、四折。先按 seed 取四折宏平均，再计算两个 seed 的均值与总体标准差。',
        '固定原图、头框眼点、GaT、圆锥候选与打分器；F09–F12仅替换定位监督目标。',
        'pure_gt2d 不含 ROI 或表面深度权重；固定候选域和样本筛选继承原表。','',
        '|组|监督|打分器|选点|3D cm ↓|2D归一化误差 ↓|共同样本3D cm ↓|拒绝率|',
        '|---|---|---|---|---:|---:|---:|---:|']
    for r in table:
        lines.append(f'|{r["variant"]}|{r["supervision"]}|{r["scorer"]}|{r["sampler"]}|'
            f'{r["distance_3d_mean"]:.4f} ± {r["distance_3d_std_population"]:.4f}|'
            f'{r["distance_2d_normalized_mean"]:.5f} ± {r["distance_2d_normalized_std_population"]:.5f}|'
            f'{r["distance_3d_common_mean"]:.4f}|{r["rejection_rate"]:.2%}|')
    lines+=['','主输出为global_mean；argmax仅作附表，不按测试结果选解码器。',
        '逐折结果、同seed配对差值与有效样本审计见summary.json及CSV；双seed不宣称统计显著。']
    (OUT/'report.md').write_text('\n'.join(lines)+'\n')


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['freeze','audit','preflight','task','aggregate','tests'])
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    p.add_argument('--fold',choices=FOLDS);p.add_argument('--variant',choices=VARIANTS)
    p.add_argument('--seed',type=int,choices=[42,43],default=42)
    a=p.parse_args()
    if a.stage=='freeze':freeze()
    elif a.stage=='audit':audit()
    elif a.stage=='preflight':preflight(a.device)
    elif a.stage=='aggregate':aggregate()
    elif a.stage=='tests':
        from experiments.mvgt_pure2d_v1.tests import run
        run()
    else:
        if not a.fold or not a.variant:p.error('--fold and --variant required')
        d=run_dir(a.fold,a.variant,a.seed);d.mkdir(parents=True,exist_ok=True)
        with (d/'task.lock').open('w') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            train(a.fold,a.variant,a.seed);evaluate(a.fold,a.variant,a.seed)


if __name__=='__main__':main()
