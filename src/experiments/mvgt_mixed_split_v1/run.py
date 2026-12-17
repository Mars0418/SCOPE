"""Original F01/F08 training/evaluation with isolated pooled-split input paths."""
import argparse, fcntl, hashlib, json, random, time
import numpy as np
import torch
from torch.nn import functional as F
from cvgte import factorial_inputs as fi, factorial_train as ft
from cvgte import direction_swap_experiment as ds, w_series as w1
from cvgte.training import atomic_json, read_jsonl, file_hash, seed_everything
from cvgte.w8_gt2d_supervision import legacy_geometry
from cvgte.uniform_decode import decode_prediction
from cvgte.evaluation import metrics_for, average_precision
from . import inputs as inp
OUT=inp.OUT
VARIANTS=inp.VARIANTS
Dataset=inp.Dataset
supervision_labels=inp.supervision_labels
label_arrays=ft.label_arrays
build_model=ft.build_model
loss=ft.loss
targets=ft.targets

def run_dir(fold,variant,seed):return OUT/fold/f'seed{seed}'/variant

def run_epoch(model, data, order, optimizer=None):
    model.train(optimizer is not None)
    totals = dict(kl_sum=0., bce_sum=0., spatial_samples=0, inout_views=0, supervised_samples=0, samples=0, skipped_batches=0)
    distances3,distances2,inlabels,inscores=[],[],[],[]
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
        if optimizer is None:
            with torch.no_grad():
                m3=y['target_valid'].bool() & y['common_localization'].bool()
                distances3.extend(torch.linalg.vector_norm(p['gaze_xyz_m']-y['target_xyz'],dim=-1)[m3].cpu().tolist())
                m2=y['location_valid'].bool()
                distances2.extend(torch.linalg.vector_norm(p['reprojected_uv']-y['uv'],dim=-1)[m2].cpu().tolist())
                mi=y['inout_valid'].bool()
                inlabels.extend(y['inout'][mi].cpu().tolist());inscores.extend(p['inout_probability'][mi].cpu().tolist())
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
    if optimizer is None:
        totals.update(distance_3d_cm=float(np.mean(distances3)) if distances3 else None,
            distance_2d_normalized=float(np.mean(distances2)) if distances2 else None,
            inout_ap=average_precision(inlabels,inscores),localization_metric_samples=len(distances3))
    return totals


def train(fold, variant, seed):
    inp.verify(fold, prepared=True)
    pre = json.loads((OUT/'preflight.json').read_text())
    assert pre['status']=='passed' and pre['protocol_sha256']==file_hash(OUT/'protocol.json')
    d = run_dir(fold,variant,seed); d.mkdir(parents=True,exist_ok=True)
    if (d/'run.json').exists() and json.loads((d/'run.json').read_text())['status']=='complete':
        return
    spec = VARIANTS[variant];rows=inp.rows()
    tr=[r for r in rows if r['split']=='train'];va=[r for r in rows if r['split']=='val']
    td=Dataset(tr,fold,variant,supervision_labels(fold,tr));vd=Dataset(va,fold,variant,supervision_labels(fold,va))
    ti,vi=td.usable_indices(),vd.usable_indices();assert len(ti) and len(vi)
    model,args,source=build_model(spec['scorer'],seed);ih=w1.state_hash(model)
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
    if first==1:
        with torch.no_grad(): initial=run_epoch(model,vd,vi)
        atomic_json(d/'initial_validation.json',dict(epoch=0,val=initial))
        print('MIXED_EPOCH0',variant,json.dumps(initial),flush=True)
    for epoch in range(first,101):
        if bad>=10:break
        full=np.random.default_rng(seed+epoch).permutation(len(tr))
        order=full[np.isin(full,ti)]
        torch.cuda.synchronize(); epoch_start=time.perf_counter()
        training=run_epoch(model,td,order,optimizer)
        torch.cuda.synchronize(); train_seconds=time.perf_counter()-epoch_start
        val_start=time.perf_counter()
        with torch.no_grad():validation=run_epoch(model,vd,vi)
        torch.cuda.synchronize(); val_seconds=time.perf_counter()-val_start
        assert np.isfinite(training['loss']) and np.isfinite(validation['loss'])
        entry=dict(epoch=epoch,train=training,val=validation,seconds=time.time()-start,train_seconds=train_seconds,val_seconds=val_seconds,
            full_order_sha256=hashlib.sha256('\n'.join(tr[i]['sample_id'] for i in full).encode()).hexdigest())
        history.append(entry);print('MIXED_EPOCH',fold,variant,seed,json.dumps(entry),flush=True)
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
    inp.verify(fold, prepared=True);d=run_dir(fold,variant,seed);out=d/'evaluation';out.mkdir(parents=True,exist_ok=True)
    assert json.loads((d/'run.json').read_text())['status']=='complete'
    c=torch.load(d/'best.pt',map_location='cpu',weights_only=True)
    assert c['protocol_sha256']==file_hash(OUT/'protocol.json')
    model,_,_=build_model(VARIANTS[variant]['scorer'],seed);assert w1.state_hash(model)==c['initial_state_sha256']
    model.load_state_dict(c['state_dict']);model=model.cuda().eval()
    rows=[r for r in inp.rows() if r['split']=='test'];data=Dataset(rows,fold,variant)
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
        a=inp.audit_table(fold)[row['sample_id']]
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
    print('MIXED_EVALUATED',fold,variant,seed,metrics['global_mean']['distance_3d']['mean'],flush=True)


def preflight():
    from unittest.mock import patch
    inp.verify(prepared=True); torch.set_num_threads(2)
    manifest=inp.rows(); tr=[r for r in manifest if r['split']=='train']; va=[r for r in manifest if r['split']=='val']
    assert not {r['sample_id'] for r in tr} & {r['sample_id'] for r in va}
    labels=supervision_labels(inp.FOLD,tr); audit=inp.audit_table()
    eligible=[r for r in tr if audit[r['sample_id']]['ray_usable'] and audit[r['sample_id']]['wse_usable'] and labels[r['sample_id']]['common_localization']]
    selected=[next(r for r in eligible if r['scene']==scene) for scene in fi.FOLDS]
    selected += [r for r in eligible if r not in selected][:8-len(selected)]
    # Replay old inputs through both loaders to verify that only input paths changed.
    old_rows=[r for r in ds.rows_for('Commons') if r['split']=='train']
    old_rows=[r for r in old_rows if fi.audit_table('Commons')[r['sample_id']]['ray_usable'] and fi.audit_table('Commons')[r['sample_id']]['wse_usable']][:8]
    old_labels=ft.supervision_labels('Commons',old_rows)
    report=[]
    for variant,spec in VARIANTS.items():
        parent=ft.Dataset(old_rows,'Commons',variant,old_labels)
        adapted=Dataset(old_rows,'Commons',variant,old_labels)
        x1,y1,_=parent.batch(range(8),'cuda')
        with patch.object(inp,'cached',side_effect=fi.cached): x2,y2,_=adapted.batch(range(8),'cuda')
        assert x1.keys()==x2.keys() and y1.keys()==y2.keys()
        for a,b in [(x1,x2),(y1,y2)]:
            for k in a: torch.testing.assert_close(a[k],b[k],rtol=0,atol=0,equal_nan=True)
        del x1,x2,y1,y2
        data=Dataset(selected,inp.FOLD,variant,labels); x,y,ids=data.batch(range(8),'cuda')
        model,_,_=build_model(spec['scorer'],42)
        ih=w1.state_hash(model)
        old_config=json.loads((ft.run_dir('Commons',variant,42)/'config.json').read_text())
        assert ih==old_config['initial_state_sha256'], 'Original initialization changed'
        model=model.cuda(); opt=torch.optim.Adam(model.parameters(),lr=1e-4)
        p=model(x); q,good=targets(y,x,spec['supervision'])
        assert good.any() and torch.isfinite(p['probabilities']).all()
        torch.testing.assert_close(p['probabilities'].sum(-1),torch.ones(8,device='cuda'))
        assert (p['probabilities'][~x['query_mask']]==0).all()
        torch.testing.assert_close(loss(p,y,x,spec['supervision'])[1]['kl'],
            F.kl_div(p['log_probabilities'][good],q[good],reduction='batchmean'),rtol=2e-5,atol=1e-6)
        before=float(loss(p,y,x,spec['supervision'])[0].detach()); del p
        for _ in range(20):
            opt.zero_grad(set_to_none=True); value,_=loss(model(x),y,x,spec['supervision']); value.backward()
            assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
            opt.step()
        with torch.no_grad(): after=float(loss(model(x),y,x,spec['supervision'])[0])
        assert after<before, (variant,before,after)
        report.append(dict(variant=variant,initial_state_sha256=ih,samples=ids,loss_before=before,
            loss_after_20_updates=after,original_loader_replay_exact=True,kl_reference_matches=True))
        print('MIXED_PREFLIGHT',variant,before,after,flush=True)
        del model,opt,x,y,q; torch.cuda.empty_cache()
    atomic_json(OUT/'preflight.json',dict(status='passed',results=report,protocol_sha256=file_hash(OUT/'protocol.json')))


def aggregate():
    import csv
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    inp.verify(prepared=True)
    reports={}; records={}; table=[]
    for variant in VARIANTS:
        d=run_dir(inp.FOLD,variant,42)
        reports[variant]=json.loads((d/'evaluation/metrics.json').read_text())
        assert reports[variant]['status']=='complete'
        records[variant]=read_jsonl(d/'evaluation/predictions_global_mean.jsonl')
    common=set.intersection(*[{r['sample_id'] for r in rr if r['status']=='predicted'} for rr in records.values()])
    for variant,r in reports.items():
        m=r['metrics']['global_mean']; cm=metrics_for([x for x in records[variant] if x['sample_id'] in common],'cm')
        history=json.loads((run_dir(inp.FOLD,variant,42)/'history.json').read_text())
        table.append(dict(variant=variant,seed=42,best_epoch=r['epoch'],epochs=len(history),
            distance_3d_cm=m['distance_3d']['mean'],distance_2d=m['distance_2d_normalized']['mean'],
            inout_ap=m['inout_ap'],common_distance_3d_cm=cm['distance_3d']['mean'],
            test_samples=r['test_samples'],abstentions=r['input_abstentions'],
            mean_train_seconds=float(np.mean([e['train_seconds'] for e in history])),
            mean_validation_seconds=float(np.mean([e['val_seconds'] for e in history]))))
    atomic_json(OUT/'summary.json',dict(status='complete',table=table,common_success_ids=sorted(common),
        split=json.loads((OUT/'split_audit.json').read_text()),
        limitation='One seed and one pooled sample split; not directly comparable with scene-held-out macro averages.'))
    with (OUT/'table.csv').open('w') as fp:
        w=csv.DictWriter(fp,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
    fig,axes=plt.subplots(2,4,figsize=(18,8))
    for i,variant in enumerate(VARIANTS):
        d=run_dir(inp.FOLD,variant,42); history=json.loads((d/'history.json').read_text())
        initial=json.loads((d/'initial_validation.json').read_text())
        for j,key in enumerate(['loss','kl','inout_bce','distance_3d_cm']):
            ax=axes[i,j]
            if key!='distance_3d_cm': ax.plot([e['epoch'] for e in history],[e['train'][key] for e in history],label='Train')
            ax.plot([0]+[e['epoch'] for e in history],[initial['val'][key]]+[e['val'][key] for e in history],label='Validation')
            ax.axvline(reports[variant]['epoch'],color='gray',linestyle=':',alpha=.6)
            ax.set_title(variant+' | '+key);ax.set_xlabel('Epoch');ax.grid(alpha=.2);ax.legend()
    fig.suptitle('Pooled 80/10/10 split, seed42 | original F01 and F08 | no smoothing')
    fig.tight_layout();fig.savefig(OUT/'training_curves.png',dpi=160);fig.savefig(OUT/'training_curves.pdf');plt.close(fig)
    print('MIXED_COMPLETE',json.dumps(table),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','finalize','preflight','task','aggregate'])
    parser.add_argument('--shard',type=int);parser.add_argument('--variant',choices=VARIANTS);a=parser.parse_args()
    torch.set_num_threads(2)
    if a.stage=='prepare':
        assert a.shard is not None and 0<=a.shard<inp.SHARDS;inp.prepare(a.shard)
    elif a.stage=='finalize':inp.finalize()
    elif a.stage=='preflight':preflight()
    elif a.stage=='aggregate':aggregate()
    else:
        assert a.variant is not None
        d=run_dir(inp.FOLD,a.variant,42);d.mkdir(parents=True,exist_ok=True)
        with (d/'task.lock').open('w') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            train(inp.FOLD,a.variant,42);evaluate(inp.FOLD,a.variant,42)


if __name__=='__main__':main()

