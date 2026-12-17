"""W2: W1 directions + input-only adaptive angular width, four folds seed42.
Sampling recipe, losses, frozen features, init and decoding remain identical to W1/S2.
"""
import argparse, hashlib, json, time
from collections import Counter
from functools import lru_cache
import numpy as np
import torch
from . import w_series as w1
from . import direction_swap_experiment as ds
from . import semantic_study as ss
from .geometry import unit, cone_rays
from .direction_lookat import angle_deg
from .surface_sampling import queries, surface_proposals
from .training import read_jsonl, atomic_json, file_hash, seed_everything, run_epoch, loss_parameters
from .model import self_supervised_loss
from .evaluation import metrics_for
from .w_series import jsonl, state_hash

OUT = ds.ROOT / 'outputs/W2_adaptive_cone_s2_v1'
FOLDS, SPEC, SEED = w1.FOLDS, w1.SPEC, w1.SEED
CONE = dict(min_degrees=6., max_degrees=30., weak_coefficient=12.,
            single_coefficient=6., disagreement_coefficient=.25)


def adaptive_cone(q, alpha, directions, fused, cancellation=False):
    q,alpha=np.asarray(q,float),np.asarray(alpha,float)
    directions=np.asarray(directions,float)
    if q.ndim!=1 or len(q)==0 or alpha.shape!=q.shape or directions.shape!=(len(q),3):
        raise ValueError('invalid per-view shape')
    if not np.isfinite(q).all() or not np.isfinite(alpha).all() or np.any((q<0)|(q>1)):
        raise ValueError('nonfinite or out-of-range quality')
    if np.any(alpha<0) or not np.isclose(alpha.sum(),1.,atol=1e-8):
        raise ValueError('invalid W1 alpha; never silently drop a view')
    directions=unit(directions); fused=unit(fused); alpha=alpha/alpha.sum()
    quality=float(q.max()); neff=float(1/np.square(alpha).sum())
    deviation=np.degrees(np.arccos(np.clip(directions@fused,-1,1)))
    disagreement=float(alpha@deviation)
    theta=(CONE['min_degrees']+CONE['weak_coefficient']*(1-quality)
           +CONE['single_coefficient']*quality/np.sqrt(neff)
           +CONE['disagreement_coefficient']*disagreement)
    theta=CONE['max_degrees'] if cancellation else float(np.clip(theta,CONE['min_degrees'],CONE['max_degrees']))
    return dict(theta_degrees=theta,Q=quality,N_eff=neff,D_degrees=disagreement,
                cancellation_fallback=bool(cancellation),
                corner_angle_degrees=float(np.degrees(np.arctan(np.sqrt(2)*np.tan(np.deg2rad(theta))))))


def verify(fold):
    p=json.loads((OUT/fold/'protocol.json').read_text())
    parent=w1.verify(fold)
    assert p['manifest_sha256']==parent['manifest_sha256']==file_hash(ds.fold_dir(fold)/'manifest.jsonl')
    assert p['parent_protocol_sha256']==file_hash(w1.OUT/fold/'protocol.json')
    for path,expected in p['source_sha256'].items():
        assert file_hash(ds.ROOT/path)==expected, 'Source changed after setup: '+path
    assert file_hash(OUT/fold/'cone_audit.jsonl')==p['cone_audit_sha256']
    assert file_hash(OUT/fold/'surface_proposals.npz')==p['surface_sha256']
    assert file_hash(OUT/fold/'config.json')==p['config_sha256']
    return p


def setup(fold):
    d=OUT/fold; d.mkdir(parents=True,exist_ok=True)
    if (d/'protocol.json').exists():
        verify(fold); print('SETUP_REUSED',fold,flush=True); return
    parent=w1.verify(fold); rows=ds.rows_for(fold)
    evidence={x['sample_id']:x for x in read_jsonl(w1.OUT/fold/'directions.jsonl')}
    wtable=w1.table(fold)
    ids,G,T,C,W,N,audit=[],[],[],[],[],[],[]
    for k,row in enumerate(rows):
        sid=row['sample_id']; record=evidence[sid]; views=record['views']
        g=wtable[sid][0].copy()
        cinfo=adaptive_cone([v['q_norm']*v['q_angle'] for v in views],
            [v['alpha'] for v in views],[v['direction_world'] for v in views],g,
            record['cancellation_fallback'])
        theta=cinfo['theta_degrees']
        with np.load(row['cache_path']) as a:
            eye,scale,interval,cloud=a['eye_xyz_m'],float(a['scene_scale_m']),a['distance_interval_m'],a['proposal_cloud']
        rays=cone_rays(g,5,theta)
        c,w,n=surface_proposals(eye,rays,cloud,scale,interval)
        ids.append(sid); G.append(g); T.append(theta); C.append(c); W.append(w); N.append(n)
        audit.append(dict(sample_id=sid,split=row['split'],direction_world=g.tolist(),
                          baseline_halfwidth_degrees=12.,**cinfo))
        if k%100==0:print('SETUP',fold,k,'/',len(rows),flush=True)
    jsonl(d/'cone_audit.jsonl',audit)
    with (d/'surface_proposals.npz.tmp').open('wb') as f:
        np.savez_compressed(f,sample_id=np.array(ids),directions=np.stack(G),theta=np.array(T),
                            centers=np.stack(C),widths=np.stack(W),counts=np.stack(N))
    (d/'surface_proposals.npz.tmp').replace(d/'surface_proposals.npz')
    cfg=json.loads((w1.OUT/fold/'config.json').read_text())
    cfg.update(experiment='W2',baseline='W1_smooth_direction_s2_v1/seed42',reference='S2',
        only_change='input-only adaptive angular halfwidth; centre direction and all other recipes fixed',
        cone=CONE,spread_degrees='per sample; see cone_audit.jsonl')
    atomic_json(d/'config.json',cfg)
    sources=['w2_adaptive_cone.py','w_series.py','semantic_study.py','direction_swap_experiment.py',
             'surface_sampling.py','geometry.py','model.py','training.py','evaluation.py']
    stats={}
    for split in ('train','val','test'):
        subset=[x for x in audit if x['split']==split]
        stats[split]={field:dict(min=float(min(x[field] for x in subset)),
            median=float(np.median([x[field] for x in subset])),
            mean=float(np.mean([x[field] for x in subset])),max=float(max(x[field] for x in subset)))
            for field in ('theta_degrees','Q','N_eff','D_degrees')}
    atomic_json(d/'protocol.json',dict(fold=fold,seed=SEED,baseline='W1',reference='S2',
        counts=dict(Counter(r['split'] for r in rows)),GT_in_inputs=False,cone=CONE,
        parent_protocol_sha256=file_hash(w1.OUT/fold/'protocol.json'),manifest_sha256=parent['manifest_sha256'],
        source_sha256={'src/cvgte/'+s:file_hash(ds.ROOT/'src/cvgte'/s) for s in sources},
        cone_audit_sha256=file_hash(d/'cone_audit.jsonl'),surface_sha256=file_hash(d/'surface_proposals.npz'),
        config_sha256=file_hash(d/'config.json'),evidence_distribution=stats,
        directions_bitwise_equal_W1=all(np.array_equal(g,wtable[sid][0]) for sid,g in zip(ids,G)),
        empty_surface_ray_fraction=float((np.stack(N)==0).mean())))
    assert all(np.array_equal(g,wtable[sid][0]) for sid,g in zip(ids,G))
    print('SETUP_COMPLETE',fold,dict(Counter(r['split'] for r in rows)),stats['train'],flush=True)


@lru_cache(maxsize=4)
def table(fold):
    with np.load(OUT/fold/'surface_proposals.npz') as t:
        return {sid:(g,float(theta),c,w,n) for sid,g,theta,c,w,n in zip(t['sample_id'].tolist(),
            t['directions'],t['theta'],t['centers'],t['widths'],t['counts'])}


def scene_input(row,fold):
    a=dict(ds.arrays(row['cache_path']))
    g,theta,c,w,n=table(fold)[row['sample_id']]
    a.update(direction_world=g,theta_degrees=theta,rays_world=cone_rays(g,5,theta).astype(np.float32),
             surface_centers=c,surface_widths=w,surface_counts=n)
    return a


class Dataset(ds.Dataset):
    def __init__(self, rows, fold, labels=None):
        super().__init__(rows, 'W2', labels); self.fold = fold

    def batch(self, indices, device):
        chosen = [self.rows[int(i)] for i in indices]; inputs = []
        for row in chosen:
            a = scene_input(row, self.fold)
            x = {k:a[k].copy() for k in ('depth_m','depth_valid','K','RT','image_hw','scene_scale_m')}
            x['semantic'] = ss.store('siglip2',row['sample_id'])['semantic']
            x['query_xyz_m'] = queries(a,row['sample_id'],'surface_mixed',self.epoch,SEED,self.jitter)[0]
            if x['query_xyz_m'].shape != (1200,3) or not np.isfinite(x['query_xyz_m']).all():
                raise ValueError('invalid candidates ' + row['sample_id'])
            inputs.append(x)
        tensors = {k:torch.from_numpy(np.stack([x[k] for x in inputs])).to(device) for k in inputs[0]}
        gt = None
        if self.labels is not None:
            lab = [ds.label_arrays(self.labels[r['sample_id']]) for r in chosen]
            gt = {k:torch.from_numpy(np.stack([x[k] for x in lab])).to(device) for k in lab[0]}
        return tensors, gt, [r['sample_id'] for r in chosen]


def smoke(fold):
    p = verify(fold); cfg = ds.configuration(fold)
    rows = [r for r in ds.rows_for(fold) if r['split']=='train']
    # One sample from each training scene; no held-out labels for the smoke optimizer.
    chosen = [next(r for r in rows if r['scene']==s) for s in FOLDS if s!=fold]
    data = Dataset(chosen,fold,ds.train_labels())
    model,args,src = ss.build_model(SPEC,SEED)
    other,_,_ = ss.build_model(SPEC,SEED)
    assert state_hash(model)==state_hash(other); del other
    model=model.cuda()
    opt=torch.optim.Adam(model.parameters(),lr=cfg['optimizer']['learning_rate'])
    fixed,gt,ids=data.batch(range(len(chosen)),'cuda')
    again,_,_=data.batch(range(len(chosen)),'cuda')
    assert torch.equal(fixed['query_xyz_m'],again['query_xyz_m'])
    data.set_epoch(1,True); jitter,_,_=data.batch(range(len(chosen)),'cuda')
    assert not torch.equal(fixed['query_xyz_m'],jitter['query_xyz_m'])
    with torch.no_grad(): before=float(self_supervised_loss(model(fixed),gt,**loss_parameters(cfg))[0])
    for _ in range(5):
        opt.zero_grad(); loss,_=self_supervised_loss(model(fixed),gt,**loss_parameters(cfg))
        if not torch.isfinite(loss): raise ValueError('nonfinite smoke loss')
        loss.backward()
        if not all(torch.isfinite(v.grad).all() for v in model.parameters() if v.grad is not None):
            raise ValueError('nonfinite smoke gradient')
        opt.step()
    with torch.no_grad():
        result=model(fixed); after=float(self_supervised_loss(result,gt,**loss_parameters(cfg))[0])
        assert torch.isfinite(result['gaze_xyz_m']).all()
    if after >= before: raise ValueError('smoke loss did not decrease')
    atomic_json(OUT/fold/'smoke.json',dict(status='passed',samples=ids,before=before,after=after,
        initialization=src,finite_gradients=True,deterministic_test=True,train_jitter=True))
    print('SMOKE',fold,before,after,flush=True)


def train(fold):
    p=verify(fold); d=OUT/fold/'seed42/W2'; d.mkdir(parents=True,exist_ok=True)
    if (d/'run.json').exists() and json.loads((d/'run.json').read_text())['status']=='complete': return
    assert json.loads((OUT/fold/'smoke.json').read_text())['status']=='passed'
    cfg=ds.configuration(fold); rows=ds.rows_for(fold); labels=ds.train_labels()
    trrows=[r for r in rows if r['split']=='train']; varows=[r for r in rows if r['split']=='val']
    td,vd=Dataset(trrows,fold,labels),Dataset(varows,fold,labels)
    model,args,src=ss.build_model(SPEC,SEED); initial_hash=state_hash(model)
    seed_everything(SEED); model=model.cuda()
    opt=torch.optim.Adam(model.parameters(),lr=cfg['optimizer']['learning_rate'])
    best=float('inf'); bad=0; history=[]; first=1; start=time.time()
    if (d/'last.pt').exists():
        c=torch.load(d/'last.pt',map_location='cpu',weights_only=False)
        assert c['initial_state_sha256']==initial_hash and c['protocol_sha256']==file_hash(OUT/fold/'protocol.json')
        model.load_state_dict(c['state_dict']); opt.load_state_dict(c['optimizer'])
        best,bad,history,first=c['best'],c['bad'],c['history'],c['epoch']+1
    for epoch in range(first,cfg['optimizer']['epochs']+1):
        if bad>=cfg['optimizer']['patience']: break
        order=np.random.default_rng(SEED+epoch).permutation(len(trrows))
        td.set_epoch(epoch,True); vd.set_epoch(0,False)
        tr=run_epoch(model,td,order,'cuda',cfg,opt)
        with torch.no_grad(): va=run_epoch(model,vd,np.arange(len(varows)),'cuda',cfg)
        if not np.isfinite(tr['loss']) or not np.isfinite(va['loss']): raise ValueError('nonfinite training')
        history.append(dict(epoch=epoch,train=tr,val=va,seconds=time.time()-start,
            order_sha256=hashlib.sha256('\n'.join(trrows[i]['sample_id'] for i in order).encode()).hexdigest()))
        print('EPOCH',fold,json.dumps(history[-1]),flush=True)
        info=dict(state_dict=model.state_dict(),model_arguments=args,variant='W2',fold=fold,seed=SEED,
            epoch=epoch,val_loss=va['loss'],init=src,initial_state_sha256=initial_hash,
            manifest_sha256=p['manifest_sha256'],protocol_sha256=file_hash(OUT/fold/'protocol.json'))
        if va['loss']<best:
            best,bad=va['loss'],0
            torch.save(info,d/'best.pt.tmp'); (d/'best.pt.tmp').replace(d/'best.pt')
        else: bad+=1
        torch.save(dict(info,optimizer=opt.state_dict(),best=best,bad=bad,history=history),d/'last.pt.tmp')
        (d/'last.pt.tmp').replace(d/'last.pt')
        atomic_json(d/'history.json',history)
        atomic_json(d/'run.json',dict(status='training',fold=fold,epoch=epoch,best_validation_loss=best,
                    train_samples=len(trrows),val_samples=len(varows),initial_state_sha256=initial_hash))
    if not history: raise RuntimeError('empty training')
    r=json.loads((d/'run.json').read_text()); r['status']='complete'; atomic_json(d/'run.json',r)


def coverage(fold, rows):
    # Evaluation-only; neither labels nor this diagnostic set theta.
    gt={x['sample_id']:x for x in read_jsonl(ds.V2/'evaluation_only.jsonl')}
    records=[]
    for row in rows:
        sid=row['sample_id']; target=ds.valid_point(gt.get(sid,{}).get('target_3d',{}))
        if target is None: continue
        info=dict(sample_id=sid)
        for name in ('W1','W2'):
            a=scene_input(row,fold) if name=='W2' else w1.scene_input(row,fold)
            theta=float(a.get('theta_degrees',12.))
            q=queries(a,sid,'surface_mixed',0,SEED,False)[0]
            g=a['direction_world']; eye=a['eye_xyz_m']; scale=float(a['scene_scale_m'])
            v=target-eye; centre=unit(g); ref=np.array([0.,1.,0.])
            if abs(centre@ref)>.99:ref=np.array([1.,0.,0.])
            right=unit(np.cross(centre,ref)); up=np.cross(right,centre); forward=float(v@centre)
            inside=forward>0 and max(abs(v@right),abs(v@up))<=forward*np.tan(np.deg2rad(theta))
            near=float(np.linalg.norm(q-target,axis=1).min())
            info[name]=dict(theta_degrees=theta,direction_error_from_input_eye_deg=angle_deg(g,v),
                gt_inside_square_cone=bool(inside),nearest_all_candidates_raw=near,
                nearest_all_candidates_scale_fraction=near/scale,covered_5pct=bool(near<=.05*scale))
        assert info['W1']['direction_error_from_input_eye_deg']==info['W2']['direction_error_from_input_eye_deg']
        records.append(info)
    jsonl(OUT/fold/'evaluation/coverage.jsonl',records)
    return {name:dict(n=len(records),mean_direction_error_deg=float(np.mean([
        x[name]['direction_error_from_input_eye_deg'] for x in records])),
        gt_in_square_cone=float(np.mean([x[name]['gt_inside_square_cone'] for x in records])),
        coverage_5pct_all_candidates=float(np.mean([x[name]['covered_5pct'] for x in records])),
        mean_nearest_all_candidates_raw=float(np.mean([x[name]['nearest_all_candidates_raw'] for x in records])))
        for name in ('W1','W2')}


def evaluate(fold):
    p=verify(fold); out=OUT/fold/'evaluation';out.mkdir(parents=True,exist_ok=True)
    d=OUT/fold/'seed42/W2'
    assert json.loads((d/'run.json').read_text())['status']=='complete'
    rows=[r for r in ds.rows_for(fold) if r['split']=='test']
    c=torch.load(d/'best.pt',map_location='cpu',weights_only=True)
    model,_,_=ss.build_model(SPEC,SEED)
    assert state_hash(model)==c['initial_state_sha256']
    baseline=w1.OUT/fold/'seed42/W1/best.pt'
    b=torch.load(baseline,map_location='cpu',weights_only=True)
    assert b['manifest_sha256']==c['manifest_sha256']==p['manifest_sha256']
    assert b['initial_state_sha256']==c['initial_state_sha256']
    assert b['model_arguments']==c['model_arguments'] and b['init']==c['init']
    model.load_state_dict(c['state_dict']);model=model.cuda().eval()
    preds=ss.predict(model,Dataset(rows,fold),rows)
    refs={'S2':read_jsonl(ss.OUT/fold/'seed42/evaluation/predictions_A3_siglip2.jsonl'),
          'W1':read_jsonl(w1.OUT/fold/'evaluation/predictions_W1.jsonl')}
    for name,ref in refs.items():
        assert [x['sample_id'] for x in ref]==[x['sample_id'] for x in preds]==[r['sample_id'] for r in rows]
    for x in preds:
        if not np.isfinite(x['gaze_xyz']).all():raise ValueError('nonfinite gaze')
        for v in x['views']:
            if not np.isfinite(v['inout_probability']):raise ValueError('nonfinite in/out')
            if v['distance_2d'] is not None and not np.isfinite(v['distance_2d']):raise ValueError('nonfinite 2D')
    jsonl(out/'predictions_W2.jsonl',preds)
    paired=ds.paired(refs['W1'],preds,'distance_3d')
    paired['note']='W2 minus W1; negative improves; frame-level bootstrap, correlated frames'
    metrics={n:metrics_for(x,'raw_calibration_unit') for n,x in dict(refs,W2=preds).items()}
    result=dict(fold=fold,seed=SEED,metrics=metrics,paired_3d_vs_W1=paired,coverage=coverage(fold,rows),
        prediction_failures=0,paired_all_test_samples=True,units_verified=False,
        checkpoints=dict(W1_epoch=b['epoch'],W2_epoch=c['epoch'],W2_val_loss=c['val_loss'],
            initial_state_sha256=c['initial_state_sha256'],baseline_sha256=file_hash(baseline)))
    atomic_json(out/'metrics.json',result)
    print('EVALUATION_COMPLETE',fold,{k:v['distance_3d']['mean'] for k,v in metrics.items()},flush=True)


def aggregate():
    reports={s:json.loads((OUT/s/'evaluation/metrics.json').read_text()) for s in FOLDS}
    names=('S2','W1','W2')
    keys=('distance_3d','distance_2d_normalized','angle_degrees_using_evaluation_gt_eye','inout_ap')
    def value(m,k):return m[k] if k=='inout_ap' else m[k]['mean']
    macro={n:{k:float(np.mean([value(reports[s]['metrics'][n],k) for s in FOLDS])) for k in keys} for n in names}
    atomic_json(OUT/'summary.json',dict(status='complete',experiment='W2',seed=SEED,folds=reports,macro=macro,
        caution='One seed; heuristic quality, not calibrated confidence; same 1200 candidates, changed angular density',
        next='Report and remind W3: all surface, 600:600, other ratios; argmax vs global mean. Do not auto-start W3.'))
    text=['# W2：自适应视锥四折实验','',
          '*四折训练、评价和汇总完成；seed42，每折一次。*','',
          '仅在W1上改变视锥宽度：6°+12°(1-Q)+6°Q/sqrt(N_eff)+0.25D，限制6°–30°。',
          '中心方向不变；1200候选、表面采样配比、GT2D监督、loss、初始化、全局平均解码均不变。','',
          '| 留出场景 | S2 3D(raw) | W1 3D(raw) | W2 3D(raw) | W2−W1 ↓ |',
          '|---|---:|---:|---:|---:|']
    for s in FOLDS:
        a,b,c=(reports[s]['metrics'][n]['distance_3d']['mean'] for n in names)
        text.append(f'| {s} | {a:.4f} | {b:.4f} | {c:.4f} | {c-b:+.4f} |')
    text+=['','| 四折等权平均 | S2 | W1 | W2 |','|---|---:|---:|---:|']
    for k in keys:text.append('| '+k+' | '+' | '.join(f'{macro[n][k]:.6f}' for n in names)+' |')
    text+=['','候选覆盖为全部候选，非模型最终有效候选；半宽为方形角网格的两轴半宽。启发式Q不是校准置信度。',
           '单seed；扩大范围会降低角向密度，因此GT进入视锥与最近候选变近并不等价。','',
           '下一步提醒W3：空间/表面采样非常重要，同时试全表面、600:600、其他比例，并对比argmax与全局平均；之后W4。等待用户指示，不自动开始W3。']
    (OUT/'report.md').write_text('\n'.join(text)+'\n')
    print(json.dumps(macro),flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['setup','run','evaluate','aggregate'])
    p.add_argument('--fold',choices=FOLDS)
    a=p.parse_args()
    if a.stage=='aggregate':aggregate()
    elif not a.fold:p.error('--fold required')
    elif a.stage=='setup':setup(a.fold)
    elif a.stage=='evaluate':evaluate(a.fold)
    else:verify(a.fold);smoke(a.fold);train(a.fold);evaluate(a.fold)


if __name__=='__main__':
    main()
