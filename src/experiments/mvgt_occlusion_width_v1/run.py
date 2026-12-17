"""Fixed GT3D/WSE, 128 vs 1152 channels crossed with soft occlusion off/on."""
import argparse
import fcntl
import hashlib
import json
import random
import shutil
import time
from pathlib import Path
import numpy as np
import torch

from cvgte import factorial_inputs as fi, factorial_train as ft
from cvgte import direction_swap_experiment as ds, semantic_study as ss, w_series as w1
from cvgte.training import atomic_json,read_jsonl,file_hash,seed_everything
from cvgte.uniform_decode import decode_prediction
from cvgte.evaluation import metrics_for
from cvgte.w8_gt2d_supervision import legacy_geometry
from experiments.mvgt_occlusion_width_v1.model import OcclusionViewScorer

OUT=fi.ROOT/'outputs/mvgt_occlusion_width_v1'
FOLDS=fi.FOLDS
VARIANTS={f'W{width}_O{int(occ)}':dict(dimension=width,occlusion=occ,
    supervision='3d',sampler='wse',scorer='new') for width in [128,1152] for occ in [False,True]}
BASELINE='W128_O0'
NEW_VARIANTS=[v for v in VARIANTS if v!=BASELINE]
POLICY=dict(variants=VARIANTS,seeds=[42,43],folds=list(FOLDS),new_training_runs=24,
    baseline='reuse F08, seeds42/43, four folds; replay validation before accepting reuse',
    inputs='unchanged frozen current-six-view geometry, head-box eyes, GaT, round cone and WSE points',
    compression='128 vs 1152: learned 1x1 semantic projection kept in both; all internal D-wide blocks use selected width; four heads unchanged',
    limitation='Width also changes parameter count and attention head width; not an isolated projection-only change',
    occlusion='add log(sigmoid((delta+.05)/.15)) to every attention head before view softmax; coefficient1; unknown depth has neutral log prior0',
    depth_scope='attention prior only; no new depth feature branch; no change to candidate or view support mask',
    supervision='exact original F08 GT3D sigma=.05*scene_scale and shared localization eligibility; KL10+BCE',
    optimizer=dict(name='Adam',lr=1e-4,batch_size=8,epochs=100,patience=10),
    validation='own validation loss selects checkpoint; primary global_mean, secondary argmax',
    concurrency_limit=None,units='cm')
targets=ft.targets
loss=ft.loss
supervision_labels=ft.supervision_labels
label_arrays=ft.label_arrays


def run_dir(fold,variant,seed):
    return ft.run_dir(fold,'F08',seed) if variant==BASELINE else OUT/fold/f'seed{seed}'/variant


def sources():
    return {str(p.relative_to(fi.ROOT)):file_hash(p) for p in sorted(Path(__file__).parent.glob('*.py'))}


def freeze():
    fi.verify()
    OUT.mkdir(parents=True,exist_ok=True)
    baseline={}
    for fold in FOLDS:
        for seed in [42,43]:
            d=run_dir(fold,BASELINE,seed)
            assert json.loads((d/'run.json').read_text())['status']=='complete'
            assert json.loads((d/'evaluation/metrics.json').read_text())['status']=='complete'
            for name in ['best.pt','config.json','history.json','evaluation/metrics.json',
                         'evaluation/predictions_global_mean.jsonl','evaluation/predictions_argmax.jsonl']:
                baseline[str((d/name).relative_to(fi.ROOT))]=file_hash(d/name)
    protocol=dict(policy=POLICY,sources=sources(),parent_protocol_sha256=file_hash(fi.OUT/'protocol.json'),
        prepared={f:file_hash(fi.OUT/f/'prepared.json') for f in FOLDS},baseline_files=baseline)
    path=OUT/'protocol.json'
    if path.exists():assert json.loads(path.read_text())==protocol,'Frozen experiment changed'
    else:
        for rel in protocol['sources']:
            dest=OUT/'source_snapshot'/rel;dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(fi.ROOT/rel,dest)
        atomic_json(path,protocol)


def verify(fold=None):
    fi.verify(fold)
    p=json.loads((OUT/'protocol.json').read_text())
    assert p['policy']==POLICY and p['sources']==sources()
    assert p['parent_protocol_sha256']==file_hash(fi.OUT/'protocol.json')
    for f in ([fold] if fold else FOLDS):assert p['prepared'][f]==file_hash(fi.OUT/f/'prepared.json')
    for rel,digest in p['baseline_files'].items():
        if fold is None or f'/{fold}/' in rel:assert file_hash(fi.ROOT/rel)==digest


def build_model(variant,seed):
    spec=VARIANTS[variant]
    args=dict(semantic_dim=1152,dimension=spec['dimension'],heads=4,gate_gamma=10.,occlusion=spec['occlusion'])
    seed_everything(seed)
    return OcclusionViewScorer(**args),args,f'fresh W7 width {spec["dimension"]} seed {seed}'


class Dataset:
    def __init__(self,rows,fold,variant,labels=None):
        self.rows,self.fold,self.variant,self.labels=rows,fold,variant,labels
        self.spec=VARIANTS[variant]
        self.parent=ft.Dataset(rows,fold,'F08',labels)

    def usable_indices(self):return self.parent.usable_indices()

    def batch(self,indices,device):
        x,y,ids=self.parent.batch(indices,device)
        if self.spec['occlusion']:
            for key in ['depth_m','depth_valid']:
                x[key]=torch.from_numpy(np.stack([ds.arrays(self.rows[int(i)]['cache_path'])[key]
                                                  for i in indices])).to(device)
        return x,y,ids


def preflight():
    verify()
    from experiments.mvgt_occlusion_width_v1.tests import run
    run()
    torch.set_num_threads(2)
    reports=[]
    for fold in FOLDS:
        rows=[r for r in ds.rows_for(fold) if r['split']=='train']
        labels=supervision_labels(fold,rows);audit=fi.audit_table(fold)
        usable=[r for r in rows if audit[r['sample_id']]['wse_usable']]
        common=[r for r in usable if labels[r['sample_id']]['common_localization']]
        chosen=[min((r for r in common if r['scene']==s),key=lambda r:audit[r['sample_id']]['wse_selected'])
                for s in FOLDS if s!=fold]
        big=max(common,key=lambda r:audit[r['sample_id']]['wse_selected'])
        if big not in chosen:chosen.append(big)
        chosen += [r for r in usable if not labels[r['sample_id']]['common_localization']][:2]
        chosen += [r for r in common if r not in chosen][:8-len(chosen)]
        assert len(chosen)==8
        reference_x,reference_y,ids=ft.Dataset(chosen,fold,'F08',labels).batch(range(8),'cuda')
        q_ref,good_ref=targets(reference_y,reference_x,'3d')
        # Verify reusable baseline both at initialization and at saved best state.
        for seed in [42,43]:
            original,_,_=ft.build_model('new',seed);replica,_,_=build_model(BASELINE,seed)
            assert w1.state_hash(original)==w1.state_hash(replica)
            original=original.cuda().eval();replica=replica.cuda().eval()
            with torch.no_grad():
                for checkpoint in [None,run_dir(fold,BASELINE,seed)/'best.pt']:
                    if checkpoint:
                        state=torch.load(checkpoint,map_location='cpu',weights_only=True)['state_dict']
                        original.load_state_dict(state);replica.load_state_dict(state)
                    a=original(reference_x);b=replica(reference_x)
                    for key in ['probabilities','inout_probability','gaze_xyz_m','view_attention']:
                        torch.testing.assert_close(a[key],b[key],rtol=0,atol=0)
            del original,replica,a,b
        del reference_x,reference_y
        for variant in NEW_VARIANTS:
            data=Dataset(chosen,fold,variant,labels);x,y,_=data.batch(range(8),'cuda')
            q,good=targets(y,x,'3d')
            torch.testing.assert_close(q,q_ref,rtol=0,atol=0);assert torch.equal(good,good_ref)
            # Same-width occlusion switches introduce no trainable parameters or RNG draws.
            for seed in [42,43]:
                a,_,_=build_model(variant,seed)
                other=f'W{VARIANTS[variant]["dimension"]}_O{int(not VARIANTS[variant]["occlusion"])}'
                b,_,_=build_model(other,seed)
                assert w1.state_hash(a)==w1.state_hash(b)
                del a,b
            model,args,_=build_model(variant,42);model=model.cuda()
            opt=torch.optim.Adam(model.parameters(),lr=1e-4)
            torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();started=time.perf_counter()
            with torch.no_grad():
                prediction=model(x);before=float(loss(prediction,y,x,'3d')[0])
                assert (prediction['probabilities'][~x['query_mask']]==0).all()
                torch.testing.assert_close(prediction['probabilities'].sum(-1),torch.ones(8,device='cuda'))
            del prediction
            for _ in range(8):
                opt.zero_grad(set_to_none=True);value,_=loss(model(x),y,x,'3d')
                assert torch.isfinite(value);value.backward()
                assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
                opt.step()
            with torch.no_grad():after=float(loss(model(x),y,x,'3d')[0])
            torch.cuda.synchronize()
            assert after<before,(fold,variant,before,after)
            peak=torch.cuda.max_memory_allocated()/1e9
            reports.append(dict(fold=fold,variant=variant,samples=ids,batch_size=8,before=before,after=after,
                peak_gpu_gb=peak,parameters=sum(p.numel() for p in model.parameters()),
                seconds=time.perf_counter()-started,gt3d_target_exactly_matches_F08=True))
            print('OW_PREFLIGHT',fold,variant,before,after,'peakGB',peak,flush=True)
            del model,opt,x,y,q;torch.cuda.empty_cache()
        del q_ref,good_ref
    atomic_json(OUT/'preflight.json',dict(status='passed',results=reports,
        protocol_sha256=file_hash(OUT/'protocol.json'),baseline_init_and_best_checkpoint_replay_exact=True,
        occlusion_pairs_share_initialization=True))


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
    assert variant in NEW_VARIANTS, "Reuse F08 baseline; do not overwrite"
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
    model,args,source=build_model(variant,seed);ih=w1.state_hash(model)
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
    if history:start=time.time()-history[-1]["seconds"]
    for epoch in range(first,101):
        if bad>=10:break
        full=np.random.default_rng(seed+epoch).permutation(len(tr))
        order=full[np.isin(full,ti)]
        torch.cuda.synchronize();train_start=time.perf_counter()
        training=run_epoch(model,td,order,optimizer)
        torch.cuda.synchronize();train_seconds=time.perf_counter()-train_start
        val_start=time.perf_counter()
        with torch.no_grad():validation=run_epoch(model,vd,vi)
        torch.cuda.synchronize();val_seconds=time.perf_counter()-val_start
        assert np.isfinite(training['loss']) and np.isfinite(validation['loss'])
        entry=dict(epoch=epoch,train=training,val=validation,seconds=time.time()-start,
            train_seconds=train_seconds,val_seconds=val_seconds,
            full_order_sha256=hashlib.sha256('\n'.join(tr[i]['sample_id'] for i in full).encode()).hexdigest())
        history.append(entry);print('OW_EPOCH',fold,variant,seed,json.dumps(entry),flush=True)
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
    model,_,_=build_model(variant,seed);assert w1.state_hash(model)==c['initial_state_sha256']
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
    print('OW_EVALUATED',fold,variant,seed,metrics['global_mean']['distance_3d']['mean'],flush=True)


def aggregate():
    import csv
    verify()
    keys=['distance_3d','distance_2d_normalized','angle_degrees_using_evaluation_gt_eye','inout_ap']
    reports={};records={};common={}
    for fold in FOLDS:
        expected_ids=None
        for variant in VARIANTS:
            for seed in [42,43]:
                d=run_dir(fold,variant,seed)/'evaluation'
                m=json.loads((d/'metrics.json').read_text());assert m['status']=='complete'
                protocol=fi.OUT if variant==BASELINE else OUT
                assert m['protocol_sha256']==file_hash(protocol/'protocol.json')
                rows=read_jsonl(d/'predictions_global_mean.jsonl')
                assert len(rows)==m['test_samples']
                ids={r['sample_id'] for r in rows if r['status']=='predicted'}
                if expected_ids is not None:assert ids==expected_ids,'Matched WSE input support changed'
                expected_ids=ids
                reports[fold,variant,seed]=m;records[fold,variant,seed]=rows
        common[fold]=expected_ids
    value=lambda m,k:m[k] if k=='inout_ap' else m[k]['mean']
    seed_metrics={};table=[];fold_rows=[];argmax=[]
    for variant,spec in VARIANTS.items():
        for seed in [42,43]:
            seed_metrics[variant,seed]={k:float(np.mean([
                value(reports[f,variant,seed]['metrics']['global_mean'],k) for f in FOLDS])) for k in keys}
            argmax.append(dict(variant=variant,seed=seed,**{k:float(np.mean([
                value(reports[f,variant,seed]['metrics']['argmax'],k) for f in FOLDS])) for k in keys}))
            for fold in FOLDS:
                m=reports[fold,variant,seed]
                fold_rows.append(dict(variant=variant,seed=seed,fold=fold,
                    **{k:value(m['metrics']['global_mean'],k) for k in keys},
                    selected_epoch=m['epoch'],abstentions=m['input_abstentions']))
        model,_,_=build_model(variant,42)
        entry=dict(variant=variant,dimension=spec['dimension'],occlusion=spec['occlusion'],
            parameters=sum(p.numel() for p in model.parameters()),reused_F08=variant==BASELINE)
        del model
        for k in keys:
            vals=[seed_metrics[variant,s][k] for s in [42,43]]
            entry[k+'_mean']=float(np.mean(vals));entry[k+'_std_population']=float(np.std(vals))
        times=[];training=[];validation=[]
        for fold in FOLDS:
            for seed in [42,43]:
                h=json.loads((run_dir(fold,variant,seed)/'history.json').read_text())
                times += [b['seconds']-a['seconds'] for a,b in zip(h,h[1:]) if b['seconds']>a['seconds']]
                training += [r['train_seconds'] for r in h if 'train_seconds' in r]
                validation += [r['val_seconds'] for r in h if 'val_seconds' in r]
        entry.update(epoch_seconds_mean=float(np.mean(times)),epoch_seconds_median=float(np.median(times)),
            train_seconds_mean=float(np.mean(training)) if training else None,
            val_seconds_mean=float(np.mean(validation)) if validation else None,
            abstentions_per_seed=sum(reports[f,variant,42]['input_abstentions'] for f in FOLDS))
        table.append(entry)
    contrasts=[]
    pairs=[('occlusion_at_128','W128_O1','W128_O0'),('occlusion_at_1152','W1152_O1','W1152_O0'),
           ('width_without_occlusion','W1152_O0','W128_O0'),('width_with_occlusion','W1152_O1','W128_O1')]
    for name,a,b in pairs:
        for seed in [42,43]:
            contrasts.append(dict(effect=name,seed=seed,**{k:seed_metrics[a,seed][k]-seed_metrics[b,seed][k] for k in keys}))
    for seed in [42,43]:
        contrasts.append(dict(effect='interaction_difference_of_differences',seed=seed,
            **{k:seed_metrics['W1152_O1',seed][k]-seed_metrics['W1152_O0',seed][k]
                    -seed_metrics['W128_O1',seed][k]+seed_metrics['W128_O0',seed][k] for k in keys}))
    atomic_json(OUT/'summary.json',dict(status='complete',table=table,fold_metrics=fold_rows,
        paired_factor_contrasts=contrasts,argmax=argmax,common_ids={f:sorted(v) for f,v in common.items()},
        seed_metrics={str(k):v for k,v in seed_metrics.items()},
        limitations=['Two seeds, no significance claim.','Width changes channel compression, capacity and head dimension together.',
                    'Runtime is measured under shared-cluster load; F08 reused from previous batch.']))
    for name,rows in [('table',table),('fold_metrics',fold_rows),('paired_factor_contrasts',contrasts)]:
        with (OUT/(name+'.csv')).open('w') as fp:
            w=csv.DictWriter(fp,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    lines=['# GT3D＋WSE：软遮挡×通道宽度','',
        '每组seed42/43、四折；先四折宏平均，再计算跨seed均值与总体标准差。W128_O0复用F08。',
        '1152维保留可学习1×1映射且内部宽度同步扩大；因此参数量和每头维度同时变化。','',
        '|配置|通道|软遮挡|3D cm ↓|2D误差 ↓|参数量|每轮中位数（秒）|',
        '|---|---:|---|---:|---:|---:|---:|']
    for r in table:
        lines.append(f'|{r["variant"]}|{r["dimension"]}|{r["occlusion"]}|'
            f'{r["distance_3d_mean"]:.4f} ± {r["distance_3d_std_population"]:.4f}|'
            f'{r["distance_2d_normalized_mean"]:.5f}|{r["parameters"]}|{r["epoch_seconds_median"]:.2f}|')
    lines+=['','所有配置使用相同候选和有效测试样本；主结果为global_mean，argmax为附表。',
        '每轮耗时来自相邻日志差，包含训练、验证及轮间保存；共享集群负载不同，耗时不等同于纯算法速度。']
    (OUT/'report.md').write_text('\n'.join(lines)+'\n')


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['freeze','preflight','task','aggregate','tests'])
    p.add_argument('--fold',choices=FOLDS);p.add_argument('--variant',choices=NEW_VARIANTS)
    p.add_argument('--seed',type=int,choices=[42,43],default=42);a=p.parse_args()
    if a.stage=='freeze':freeze()
    elif a.stage=='preflight':preflight()
    elif a.stage=='aggregate':aggregate()
    elif a.stage=='tests':
        from experiments.mvgt_occlusion_width_v1.tests import run
        run()
    else:
        if not a.fold or not a.variant:p.error('--fold and --variant required')
        d=run_dir(a.fold,a.variant,a.seed);d.mkdir(parents=True,exist_ok=True)
        with (d/'task.lock').open('w') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            train(a.fold,a.variant,a.seed);evaluate(a.fold,a.variant,a.seed)


if __name__=='__main__':main()
