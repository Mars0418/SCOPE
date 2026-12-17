"""GT-only candidate geometry experiment, dependency-gated and resumable."""
import argparse,hashlib,json,os,time
from pathlib import Path
import numpy as np
import torch
from .training import atomic_json,file_hash,read_jsonl,seed_everything
from .xyz_geometry_data import ROOT,OUTPUT,DIRECT,GeometryDataset,geometry_cache,prepare
from .model_xyz_geometry import MultiViewGeometryDecoder,geometry_distribution_loss,project_candidates,INPUT_KEYS
from .model_xyz import normalized_projection
from .evaluation import metrics_for,valid_point,summary

CONFIG=dict(seed=42,coordinate_unit='raw_calibration_unit',
    model=dict(semantic_dim=1024,dimension=256,heads=8,decoder_layers=3,dropout=.1),
    optimizer=dict(name='Adam',learning_rate=1e-4,batch_size=8,epochs=100,patience=10,gradient_clip=1.),
    loss=dict(beta=.01,front_weight=.1,distribution_weight=.25,distribution_sigma=.025),
    primary_output='Probability expectation XYZ; MAP diagnostic only',precision='float32',
    checkpoint_selection='Validation total loss only; no test GT selection',
    distribution_target='Soft target from mean valid-view squared normalized GT2D reprojection energy; no depth/pseudo ROI target')

def label_path():return Path(json.loads((DIRECT/'prepare_summary.json').read_text())['gt_labels2d_path'])
def evaluation_path():return Path(json.loads((DIRECT/'prepare_summary.json').read_text())['evaluation_labels_path'])

def artifact_lock(output):
    result=dict(source_sha256={name:file_hash(ROOT/'src/cvgte'/name) for name in
        ('model_xyz_geometry.py','xyz_geometry_data.py','xyz_geometry_experiment.py','model_xyz.py','xyz_data.py')},
        initial_state_sha256=file_hash(output/'initial_state.pt'),gt_labels_sha256=file_hash(label_path()),
        direct_manifest_sha256=file_hash(DIRECT/'manifest.jsonl'),
        direct_feature_provenance_sha256=file_hash(DIRECT/'cache_provenance.json'),
        prior_provenance_sha256=file_hash(ROOT/'outputs/gazelle_prior_v1/provenance.json'),
        geometry_provenance_sha256=file_hash(output/'geometry_provenance.json'))
    if (output/'manifest.jsonl').exists():result['manifest_sha256']=file_hash(output/'manifest.jsonl')
    return result

def establish(output):
    seed_everything(42);model=MultiViewGeometryDecoder(**CONFIG['model'])
    path=output/'initial_state.pt'
    if path.exists():
        old=torch.load(path,map_location='cpu',weights_only=True)
        if old['model_arguments']!=CONFIG['model']:raise RuntimeError('Geometry initialization config changed')
    else:torch.save(dict(state_dict=model.state_dict(),model_arguments=CONFIG['model'],seed=42),path)
    info=dict(config=CONFIG,initial_state_sha256=file_hash(path),
        parameter_count=sum(p.numel() for p in model.parameters()),allowed_inputs=list(INPUT_KEYS),
        source_sha256={name:file_hash(ROOT/'src/cvgte'/name) for name in
            ('model_xyz_geometry.py','xyz_geometry_data.py','xyz_geometry_experiment.py')},
        gt_labels_sha256=file_hash(label_path()),direct_manifest_sha256=file_hash(DIRECT/'manifest.jsonl'),
        no_GT3D_training=True,no_eye_input=True,no_GaT_input=True)
    if (output/'manifest.jsonl').exists():
        rows=read_jsonl(output/'manifest.jsonl')
        info.update(manifest_sha256=file_hash(output/'manifest.jsonl'),counts={s:sum(r['split']==s for r in rows) for s in ('train','val','test')})
    atomic_json(output/'protocol.json',info)
    return info

def load_model(output,device,trained=False):
    c=torch.load(output/('gt/best.pt' if trained else 'initial_state.pt'),map_location='cpu',weights_only=True)
    model=MultiViewGeometryDecoder(**c['model_arguments']).to(device);model.load_state_dict(c['state_dict'])
    return model,c

def run_epoch(model,dataset,order,optimizer=None):
    model.train(optimizer is not None);device=next(model.parameters()).device
    totals=dict(localization=0.,front=0.,inout_bce=0.,distribution_ce=0.,target_entropy=0.,candidate_min_energy=0.,
        spatial_samples=0,inout_views=0,supervised_samples=0,samples=0)
    for off in range(0,len(order),8):
        inp,lab,_=dataset.batch(order[off:off+8],device)
        with torch.set_grad_enabled(optimizer is not None):
            out=model(inp);loss,d=geometry_distribution_loss(out,lab,**CONFIG['loss'])
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite geometry loss')
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                if int(d['supervised_samples']):
                    loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True);optimizer.step()
        ns,nv=int(d['spatial_samples']),int(d['inout_views'])
        for key in ('localization','front','distribution_ce','target_entropy','candidate_min_energy'):totals[key]+=float(d[key])*ns
        totals['inout_bce']+=float(d['inout_bce'])*nv
        totals['spatial_samples']+=ns;totals['inout_views']+=nv;totals['supervised_samples']+=int(d['supervised_samples']);totals['samples']+=len(inp['semantic'])
    for key in ('localization','front','distribution_ce','target_entropy','candidate_min_energy'):totals[key]/=max(totals['spatial_samples'],1)
    totals['inout_bce']/=max(totals['inout_views'],1)
    totals['loss']=totals['localization']+totals['inout_bce']+.1*totals['front']+.25*totals['distribution_ce']
    return totals

def smoke(output,steps=200):
    establish(output);locked=artifact_lock(output);seed_everything(42);rows=read_jsonl(output/'smoke_manifest.jsonl')
    if len(rows)!=8 or any(r['split']!='train' for r in rows):raise RuntimeError('Eight train samples required')
    dataset=GeometryDataset(rows,label_path());model,_=load_model(output,'cuda');opt=torch.optim.Adam(model.parameters(),lr=1e-4)
    before=run_epoch(model,dataset,np.arange(8));history=[];started=time.time()
    for step in range(1,steps+1):
        stats=run_epoch(model,dataset,np.arange(8),opt)
        if step%20==0:
            history.append(dict(step=step,**stats));print(json.dumps(dict(step=step,loss=stats['loss'],localization=stats['localization'],distribution_ce=stats['distribution_ce'])),flush=True)
    with torch.no_grad():after=run_epoch(model,dataset,np.arange(8))
    inp,_,_=dataset.batch(range(8),'cuda')
    with torch.no_grad():out=model.eval()(inp)
    passed=bool(after['loss']<before['loss'] and after['localization']<before['localization'] and
        after['distribution_ce']<before['distribution_ce'] and torch.isfinite(out['gaze_xyz']).all())
    report=dict(status='complete',passed=passed,before=before,after=after,steps=steps,history=history,
        seconds=time.time()-started,sample_ids=[r['sample_id'] for r in rows],
        probability_sum_max_error=float((out['probabilities'].sum(-1)-1).abs().max()),
        posterior_variance=out['posterior_variance'].cpu().tolist(),
        mean_to_candidate_raw=out['mean_to_candidate'].cpu().tolist(),
        model_source_sha256=file_hash(ROOT/'src/cvgte/model_xyz_geometry.py'),
        experiment_source_sha256=file_hash(ROOT/'src/cvgte/xyz_geometry_experiment.py'),
        depth_center_convention='Depth only: sample uv+(.5/width,.5/height); feature and heat grids unchanged',
        artifact_lock=locked,
        note='Train-only chain validation, not generalization or full reproduction')
    atomic_json(output/'smoke.json',report)
    if not passed:raise RuntimeError('Geometry smoke failed: total/location/CE must decline')
    return report

def coverage(output,smoke_only=False):
    rows=read_jsonl(output/('smoke_manifest.jsonl' if smoke_only else 'manifest.jsonl'))
    gt2={r['sample_id']:r for r in read_jsonl(label_path())}
    # 3D labels here are evaluation-only diagnostics, never candidate generation/loss.
    gt3={r['sample_id']:r for r in read_jsonl(evaluation_path())}
    details=[];align_errors=[];depth_valid=[];fallback=[]
    for r in rows:
        inp,_,_=GeometryDataset([r]).batch([0],'cpu');a=geometry_cache(r['geometry_cache_path'])
        with torch.no_grad():uv,z,_=project_candidates(inp['candidate_xyz'],inp)
        lab=gt2[r['sample_id']];mask=np.asarray(lab['location_valid'],bool)
        error=(uv[0].numpy()-np.asarray(lab['uv'])[:,None]).clip(-100,100)**2
        energy=error.mean(-1)+np.maximum(.01-z[0].numpy(),0).clip(0,100)**2
        joint=(energy*mask[:,None]).sum(0)/max(mask.sum(),1)
        score=-(joint-joint.min())/(2*CONFIG['loss']['distribution_sigma']**2)
        probability=np.exp(np.maximum(score,-745));probability/=probability.sum()
        target=valid_point(gt3.get(r['sample_id'],{}).get('target_3d',{}))
        raw_min=float(np.linalg.norm(a['candidate_xyz']-target,axis=-1).min()) if target is not None else None
        scale=float(inp['world_scale'][0]);entropy=float(-(probability*np.log(np.maximum(probability,1e-300))).sum())
        with np.load(r['geometry_cache_path']) as archive:audit=json.loads(str(archive['audit_json']))
        if 'returned_RT_max_error' in audit:align_errors.append(audit['returned_RT_max_error'])
        depth_valid.append(audit.get('valid_fraction',0))
        if audit.get('fallback'):fallback.append(dict(sample_id=r['sample_id'],error=audit['fallback']))
        details.append(dict(sample_id=r['sample_id'],split=r['split'],location_views=int(mask.sum()),
            nearest_3d_raw=raw_min,nearest_3d_normalized=raw_min/scale if raw_min is not None else None,
            candidate_min_reprojection_RMS=float(np.sqrt(joint.min())) if mask.any() else None,
            target_entropy=entropy if mask.any() else None,
            surface_excluded_by_numerical_clip=audit['candidates'].get('surface_excluded_by_numerical_clip',0),
            bounds_normalized=audit['candidates']['bounds_normalized'],surface_points=audit['candidates']['surface_points']))
    reports={}
    for split in ('train','val','test'):
        chosen=[d for d in details if d['split']==split]
        valid=[d for d in chosen if d['candidate_min_reprojection_RMS'] is not None]
        reports[split]=dict(samples=len(chosen),nearest_3d_raw=summary([d['nearest_3d_raw'] for d in chosen if d['nearest_3d_raw'] is not None]),
            nearest_3d_normalized=summary([d['nearest_3d_normalized'] for d in chosen if d['nearest_3d_normalized'] is not None]),
            candidate_min_reprojection_RMS=summary([d['candidate_min_reprojection_RMS'] for d in valid]),
            fraction_gt_reprojection_within_sigma=float(np.mean([d['candidate_min_reprojection_RMS']<=.025 for d in valid])) if valid else None,
            fraction_gt_reprojection_beyond_3sigma=float(np.mean([d['candidate_min_reprojection_RMS']>.075 for d in valid])) if valid else None,
            target_entropy=summary([d['target_entropy'] for d in valid]))
    prefix='smoke_' if smoke_only else ''
    with (output/(prefix+'coverage_details.jsonl')).open('w') as h:
        for d in details:h.write(json.dumps(d)+'\n')
    result=dict(results=reports,depth_valid_fraction=summary(depth_valid),returned_RT_max_error=summary(align_errors),
        depth_failures=fallback,GT_usage='Evaluation-only diagnostics; never changes positions/bounds/selection or validation model choice',
        temperature=.025,distribution_weight=.25,
        numeric_surface_exclusion_count=sum(d['surface_excluded_by_numerical_clip'] for d in details))
    atomic_json(output/(prefix+'coverage.json'),result)
    if not smoke_only:
        # No test-based gate: train/val coverage only, predeclared generous tolerance.
        acceptable=all(reports[s]['fraction_gt_reprojection_beyond_3sigma'] is not None and
            reports[s]['fraction_gt_reprojection_beyond_3sigma']<=.20 for s in ('train','val'))
        atomic_json(output/'coverage_gate.json',dict(passed=acceptable,rule='train and val <=20% supervised samples have nearest RMS >3sigma; no sample exclusion',
            distributions=reports,requires_user_or_root_review_if_failed=True))
        if not acceptable:raise RuntimeError('Candidate coverage gate failed; inspect sparse candidate/GT-label geometry conflict before training')
    return result

def train(output):
    smoked=json.loads((output/'smoke.json').read_text())
    if not smoked.get('passed'):raise RuntimeError('Smoke must pass')
    if smoked.get('model_source_sha256')!=file_hash(ROOT/'src/cvgte/model_xyz_geometry.py') or smoked.get('experiment_source_sha256')!=file_hash(ROOT/'src/cvgte/xyz_geometry_experiment.py'):
        raise RuntimeError('Smoke must match final source code, including depth center fix')
    if smoked.get('artifact_lock')!=artifact_lock(output):raise RuntimeError('Smoke source/labels/init/features/priors/manifest lock changed')
    if not json.loads((output/'coverage_gate.json').read_text()).get('passed'):raise RuntimeError('Train/val coverage gate must pass')
    protocol=json.loads((output/'protocol.json').read_text())
    for key in ('initial_state_sha256','gt_labels_sha256','manifest_sha256'):
        if protocol[key]!=smoked['artifact_lock'][key]:raise RuntimeError('Pre-training protocol differs from smoke lock: '+key)
    seed_everything(42);model,_=load_model(output,'cuda')
    rows=read_jsonl(output/'manifest.jsonl');training=[r for r in rows if r['split']=='train'];validation=[r for r in rows if r['split']=='val']
    if (len(training),len(validation),sum(r['split']=='test' for r in rows))!=(1234,208,582):raise RuntimeError('Locked counts changed')
    td,vd=GeometryDataset(training,label_path()),GeometryDataset(validation,label_path())
    opt=torch.optim.Adam(model.parameters(),lr=1e-4);destination=output/'gt';destination.mkdir(exist_ok=True)
    history=[];best=float('inf');bad=0;start=1;started=time.time();best_epoch=0
    if (destination/'last.pt').exists():
        c=torch.load(destination/'last.pt',map_location='cpu',weights_only=False)
        if c['config']!=CONFIG or c['manifest_sha256']!=protocol['manifest_sha256']:raise RuntimeError('Resume protocol changed')
        if c.get('artifact_lock')!=smoked['artifact_lock']:raise RuntimeError('Resume artifact lock changed')
        if 'torch_rng_state' not in c or 'cuda_rng_states' not in c:raise RuntimeError('Resume requires saved RNG states for exact dropout sequence')
        model.load_state_dict(c['state_dict']);opt.load_state_dict(c['optimizer_state']);history=c['history'];best=c['best'];bad=c['bad'];start=c['epoch']+1;best_epoch=c['best_epoch']
        torch.set_rng_state(c['torch_rng_state']);torch.cuda.set_rng_state_all(c['cuda_rng_states'])
    for epoch in range(start,101):
        order=np.random.default_rng(42+epoch).permutation(len(training));tr=run_epoch(model,td,order,opt)
        with torch.no_grad():va=run_epoch(model,vd,np.arange(len(validation)))
        digest=hashlib.sha256('\n'.join(training[i]['sample_id'] for i in order).encode()).hexdigest()
        history.append(dict(epoch=epoch,train=tr,val=va,order_sha256=digest,elapsed_seconds=time.time()-started))
        checkpoint=dict(state_dict=model.state_dict(),model_arguments=CONFIG['model'],source='gt',epoch=epoch,val_loss=va['loss'],
            config=CONFIG,manifest_sha256=protocol['manifest_sha256'],initial_state_sha256=protocol['initial_state_sha256'],coordinate_unit='raw_calibration_unit',artifact_lock=smoked['artifact_lock'])
        if va['loss']<best:
            best,bad,best_epoch=va['loss'],0,epoch
            torch.save(checkpoint,destination/'best.pt.tmp');os.replace(destination/'best.pt.tmp',destination/'best.pt')
        else:bad+=1
        state=dict(checkpoint,optimizer_state=opt.state_dict(),history=history,best=best,bad=bad,best_epoch=best_epoch,
            torch_rng_state=torch.get_rng_state(),cuda_rng_states=torch.cuda.get_rng_state_all())
        torch.save(state,destination/'last.pt.tmp');os.replace(destination/'last.pt.tmp',destination/'last.pt')
        atomic_json(destination/'history.json',history)
        atomic_json(destination/'run.json',dict(status='training',source='gt',epochs_completed=epoch,best_epoch=best_epoch,best_validation_loss=best,elapsed_seconds=time.time()-started))
        print(json.dumps(history[-1]),flush=True)
        if bad>=10:break
    result=json.loads((destination/'run.json').read_text());result['status']='complete';atomic_json(destination/'run.json',result)
    return result

def evaluate(output):
    model,checkpoint=load_model(output,'cuda',True);model.eval()
    if checkpoint.get('artifact_lock')!=artifact_lock(output):raise RuntimeError('Evaluation source/labels/manifest/input provenance differs from training checkpoint')
    records=[r for r in read_jsonl(output/'manifest.jsonl') if r['split']=='test']
    gt2={r['sample_id']:r for r in read_jsonl(label_path()) if r['split']=='test'}
    gt3={r['sample_id']:r for r in read_jsonl(evaluation_path())}
    dataset=GeometryDataset(records);predictions=[];diagnostics=[]
    with torch.no_grad():
        for offset in range(0,len(records),8):
            indices=list(range(offset,min(offset+8,len(records))))
            inp,_,ids=dataset.batch(indices,'cuda');out=model(inp)
            xyz=out['gaze_xyz'].cpu().numpy();uv=normalized_projection(out['gaze_xyz'],inp,epsilon=1e-8,positive_only=False)[0].cpu().numpy()
            probability=out['inout_probability'].cpu().numpy();map_xyz=out['map_xyz'].cpu().numpy()
            if not np.isfinite(xyz).all() or not np.isfinite(uv).all():raise RuntimeError('Nonfinite test output')
            for j,index in enumerate(indices):
                sid=ids[j];label=gt2[sid];target=valid_point(gt3.get(sid,{}).get('target_3d',{}));eye=valid_point(gt3.get(sid,{}).get('eye_3d',{}))
                angle=None
                if target is not None and eye is not None:
                    a,b=xyz[j]-eye,target-eye
                    if np.linalg.norm(a)>1e-10 and np.linalg.norm(b)>1e-10:angle=float(np.degrees(np.arccos(np.clip(a@b/np.linalg.norm(a)/np.linalg.norm(b),-1,1))))
                views=[]
                for c,camera in enumerate(label['cameras']):
                    valid=bool(label['location_valid'][c]);z=float(inp['RT'][j,c,2,:3].cpu().numpy()@xyz[j]+inp['RT'][j,c,2,3].item())
                    views.append(dict(camera=camera,predicted_uv=uv[j,c].tolist(),predicted_camera_z=z,predicted_in_front=z>0,projected_finite=True,
                        gt_uv=label['uv'][c] if valid else None,distance_2d_valid=valid,distance_2d=float(np.linalg.norm(uv[j,c]-label['uv'][c])) if valid else None,
                        inout_probability=float(probability[j,c]),inout_gt=label['inout'][c],inout_valid=label['inout_valid'][c],head_visible=bool(inp['head_valid'][j,c])))
                predictions.append(dict(sample_id=sid,scene=records[index]['scene'],source='gt',gaze_xyz=xyz[j].tolist(),coordinate_unit='raw_calibration_unit',
                    target_gt_xyz=target.tolist() if target is not None else None,target_gt_valid=target is not None,
                    distance_3d=float(np.linalg.norm(xyz[j]-target)) if target is not None else None,angle_degrees=angle,views=views))
                diagnostics.append(dict(sample_id=sid,map_xyz=map_xyz[j].tolist(),map_distance_3d=float(np.linalg.norm(map_xyz[j]-target)) if target is not None else None,
                    posterior_variance_normalized=float(out['posterior_variance'][j]),mean_to_nearest_candidate_raw=float(out['mean_to_candidate'][j]),
                    max_probability=float(out['probabilities'][j].max()),
                    entropy=float(-(out['probabilities'][j]*out['probabilities'][j].clamp_min(1e-12).log()).sum())))
    dest=output/'evaluation';dest.mkdir(exist_ok=True)
    for name,rows in [('predictions_gt.jsonl',predictions),('distribution_diagnostics.jsonl',diagnostics)]:
        with (dest/name).open('w') as h:
            for row in rows:h.write(json.dumps(row,allow_nan=False)+'\n')
    metrics=dict(test_scene='Kitchen',test_input_samples=len(records),prediction_failures=[],coordinate_unit='raw_calibration_unit',
        gt_2d_supervised=metrics_for(predictions,'raw_calibration_unit'),
        scope_note='Frozen DINO + frozen GazeLLE prior + calibrated 3D candidate fusion; GT2D supervision, DA3 soft depth; no eye/GaT/cone',
        diagnostic_only=dict(map_distance_3d_raw=summary([d['map_distance_3d'] for d in diagnostics if d['map_distance_3d'] is not None]),
            posterior_variance=summary([d['posterior_variance_normalized'] for d in diagnostics]),
            mean_to_nearest_candidate_raw=summary([d['mean_to_nearest_candidate_raw'] for d in diagnostics])),
        checkpoint_epoch=checkpoint['epoch'],primary_output='Expectation XYZ locked before test; MAP not selected by test error')
    atomic_json(dest/'metrics.json',metrics)
    render(output,records,predictions)
    return metrics

def render(output,records,predictions):
    from PIL import Image,ImageDraw
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from .xyz_data import input_cache,load_images
    dest=output/'evaluation';(dest/'montages').mkdir(exist_ok=True)
    sorted_rows=sorted([p for p in predictions if p['distance_3d'] is not None],key=lambda p:p['distance_3d'])
    by_id={r['sample_id']:r for r in records};baseline_path=DIRECT/'evaluation/predictions_gt.jsonl'
    baseline={r['sample_id']:r for r in read_jsonl(baseline_path)} if baseline_path.exists() else {}
    selected=[]
    for tag,i in [('best',0),('median',len(sorted_rows)//2),('worst',len(sorted_rows)-1)]:
        if not sorted_rows:continue
        p=sorted_rows[i];r=by_id[p['sample_id']];images=load_images(r,input_cache(r['cache_path']))
        canvas=Image.new('RGB',(1344,1030),'#111827');draw=ImageDraw.Draw(canvas)
        draw.text((10,8),p['sample_id']+' | '+tag+' | yellow GT / cyan baseline / magenta geometry',fill='white')
        for c,image in enumerate(images):
            panel=Image.new('RGB',(448,496),'#374151');panel.paste(Image.fromarray(image),(0,0));d=ImageDraw.Draw(panel)
            notes=[];old=baseline.get(p['sample_id'],{}).get('views',[None]*6)[c]
            for name,view,color,is_gt in [('GT',p['views'][c],'yellow',True),('baseline',old,'cyan',False),('geometry',p['views'][c],'magenta',False)]:
                if view is None:continue
                xy=view['gt_uv'] if is_gt else view['predicted_uv']
                if not is_gt and not view['predicted_in_front']:notes.append(name+':behind');continue
                if xy is None:notes.append(name+':invalid');continue
                x,y=np.asarray(xy)*448
                if 0<=x<448 and 0<=y<448:d.ellipse((x-6,y-6,x+6,y+6),outline=color,width=3)
                else:notes.append(name+':out')
            d.text((8,452),'Cam'+str(c+1)+' '+', '.join(notes),fill='white')
            canvas.paste(panel,((c%3)*448,30+(c//3)*496))
        name=p['sample_id'].replace('/','__')+'_'+tag+'.png';canvas.save(dest/'montages'/name)
        selected.append(dict(sample_id=p['sample_id'],selection=tag,relative_path='montages/'+name,distance_3d=p['distance_3d']))
    atomic_json(dest/'visualization_selection.json',selected)
    history=json.loads((output/'gt/history.json').read_text());fig,ax=plt.subplots(figsize=(9,4))
    for split in ('train','val'):ax.plot([h['epoch'] for h in history],[h[split]['loss'] for h in history],label=split)
    ax.set_xlabel('Epoch');ax.set_ylabel('GT geometry total loss');ax.legend();fig.tight_layout();fig.savefig(dest/'training_curves.png',dpi=150);plt.close(fig)
    html=['<!doctype html><meta charset="utf-8"><h1>GT geometry candidate fusion</h1><p>Yellow GT; cyan previous direct XYZ baseline; magenta geometry. Behind-camera predictions are marked, not drawn.</p><img src="training_curves.png" width="900">']
    for row in selected:html.append('<h2>'+row['sample_id']+' '+row['selection']+'</h2><img width="1200" src="'+row['relative_path']+'">')
    (dest/'index.html').write_text('\n'.join(html))

def main():
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=('prepare-smoke','prepare','smoke','coverage-smoke','coverage','train','evaluate'))
    parser.add_argument('--output',type=Path,default=OUTPUT);args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    if args.command.startswith('prepare'):result=prepare(args.output,args.command=='prepare-smoke')
    elif args.command=='smoke':result=smoke(args.output)
    elif args.command.startswith('coverage'):result=coverage(args.output,args.command=='coverage-smoke')
    elif args.command=='train':result=train(args.output)
    else:result=evaluate(args.output)
    print(json.dumps(result),flush=True)
if __name__=='__main__':main()
