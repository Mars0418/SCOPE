"""W1 only: S2 paired four-fold smooth direction fusion, fixed seed42.
No candidate recipe/loss/eye/encoder change. W2-W4 are not implemented.
"""
import argparse, hashlib, json, time
from collections import Counter
from functools import lru_cache
import numpy as np
import torch
from . import direction_swap_experiment as ds
from . import semantic_study as ss
from . import a3_surface_experiment as a3
from .direction_lookat import GAT_BASIS, lookat_rotation, crop_centre_ray, angle_deg
from .geometry import unit, cone_rays
from .surface_sampling import queries, surface_proposals
from .training import read_jsonl, atomic_json, file_hash, seed_everything, run_epoch, loss_parameters
from .model import self_supervised_loss
from .evaluation import metrics_for

OUT = ds.ROOT / 'outputs/W1_smooth_direction_s2_v1'
FOLDS = ss.FOLDS
SPEC = ss.VARIANTS['A3_siglip2']
ETA, KAPPA, GAMMA, SEED = .15, 1., 1., 42


def jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(''.join(json.dumps(x, allow_nan=False) + '\n' for x in records))
    tmp.replace(path)


def state_hash(model):
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode()); h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def smooth_weights(norms, cosine, r0):
    r, c = np.asarray(norms, float), np.asarray(cosine, float)
    if (r.shape != c.shape or not len(r) or not np.isfinite(r).all()
            or not np.isfinite(c).all() or np.any(r <= 0) or not np.isfinite(r0) or r0 <= 0):
        raise ValueError('Invalid per-view evidence; do not silently remove this sample')
    qr = r*r / (r*r + r0*r0)
    qp = ETA + (1-ETA)*np.exp(KAPPA*(np.clip(c, -1, 1)-1))
    w = (qr*qp)**GAMMA
    return w/w.sum(), qr, qp


def fuse_views(views, gat, head, RT, eye, norms, r0):
    ids = np.flatnonzero(head)
    if len(ids) != len(gat) or len(ids) != len(norms):
        raise ValueError('head/GaT/raw view order mismatch')
    directions, cosine = [], []
    for j, i in enumerate(ids):
        R, t = RT[i, :, :3], RT[i, :, 3]
        g = unit(R.T @ lookat_rotation(crop_centre_ray(views[i])) @ GAT_BASIS @ unit(gat[j]))
        directions.append(g); cosine.append(float(g @ unit(-R.T @ t - eye)))
    alpha, qr, qp = smooth_weights(norms, cosine, r0)
    vector = (alpha[:, None]*directions).sum(0)
    cancellation = np.linalg.norm(vector) < 1e-8
    g = unit(directions[int(np.argmax(alpha))] if cancellation else vector)
    detail = [dict(camera_index=int(i), psi_deg=float(np.degrees(np.arccos(np.clip(cosine[j], -1, 1)))),
                   raw_norm=float(norms[j]), q_norm=float(qr[j]), q_angle=float(qp[j]),
                   alpha=float(alpha[j]), direction_world=directions[j].tolist())
              for j, i in enumerate(ids)]
    return g, detail, bool(cancellation)


@lru_cache(maxsize=1)
def raw_table():
    return {x['sample_id']: x for scene in FOLDS for x in read_jsonl(
        ds.ROOT / 'outputs/direction_weight_grid_v1/gat_raw' / (scene + '.jsonl'))}


def protocol(fold):
    return json.loads((OUT/fold/'protocol.json').read_text())


def verify(fold):
    p = protocol(fold)
    assert p['manifest_sha256'] == file_hash(ds.fold_dir(fold)/'manifest.jsonl')
    for path, expected in p['source_sha256'].items():
        assert file_hash(ds.ROOT/path) == expected, 'Source changed after setup: ' + path
    assert file_hash(OUT/fold/'directions.jsonl') == p['directions_sha256']
    assert file_hash(OUT/fold/'surface_proposals.npz') == p['surface_sha256']
    return p

def setup(fold):
    d = OUT/fold; d.mkdir(parents=True, exist_ok=True)
    if (d/'protocol.json').exists():
        verify(fold); print('SETUP_REUSED', fold, flush=True); return
    rows = ds.rows_for(fold); training = [r for r in rows if r['split'] == 'train']; raw = raw_table()
    train_norms = np.concatenate([np.linalg.norm(raw[r['sample_id']]['raw'], axis=1) for r in training])
    if not np.isfinite(train_norms).all() or np.any(train_norms <= 0): raise ValueError('bad train norm')
    r0 = float(np.median(train_norms))
    ids, directions, C, W, N, audit = [], [], [], [], [], []
    max_difference = 0.
    for k, row in enumerate(rows):
        sid = row['sample_id']; rec = raw[sid]
        with np.load(row['feature_cache_path']) as f:
            gat, head, eye, RT = (f[z] for z in ('camera_directions_gat', 'head_available', 'eye_xyz_m', 'RT'))
        raw_vectors = np.asarray(rec['raw'])
        diff = float(np.abs(unit(raw_vectors)-unit(gat)).max()); max_difference = max(max_difference, diff)
        raw_angle = float(np.degrees(np.arccos(np.clip((unit(raw_vectors)*unit(gat)).sum(-1),-1,1))).max())
        # Historical re-export has one low-norm view differing by 0.475 deg. Keep S2 direction.
        if raw_angle > 1. or abs(diff-float(rec['cached_max_abs_diff'])) > 1e-5:
            raise ValueError(f'{sid}: raw/cache identity mismatch, angle={raw_angle}, diff={diff}')
        norms = np.linalg.norm(raw_vectors, axis=1)
        g, views, fallback = fuse_views(row['views'], gat, head, RT, eye, norms, r0)
        with np.load(row['cache_path']) as a:
            if not np.allclose(eye, a['eye_xyz_m'], atol=1e-5): raise ValueError('eye cache mismatch')
            scale, interval, cloud = float(a['scene_scale_m']), a['distance_interval_m'], a['proposal_cloud']
        rays = cone_rays(g.astype(np.float32), 5, 12)
        c, w, n = surface_proposals(eye, rays, cloud, scale, interval)
        ids.append(sid); directions.append(g.astype(np.float32)); C.append(c); W.append(w); N.append(n)
        audit.append(dict(sample_id=sid, split=row['split'], direction_world=g.tolist(), views=views,
                          cancellation_fallback=fallback, raw_cached_difference=diff,
                          raw_cached_max_angle_deg=raw_angle,
                          change_from_S2_deg=angle_deg(g, ds.direction_table()[sid])))
        if k % 100 == 0: print('SETUP', fold, k, '/', len(rows), flush=True)
    jsonl(d/'directions.jsonl', audit)
    with (d/'surface_proposals.npz.tmp').open('wb') as f:
        np.savez_compressed(f, sample_id=np.array(ids), directions=np.stack(directions),
                            centers=np.stack(C), widths=np.stack(W), counts=np.stack(N))
    (d/'surface_proposals.npz.tmp').replace(d/'surface_proposals.npz')
    cfg = ds.configuration(fold)
    cfg.update(experiment='W1', baseline='S2/A3_siglip2/seed42', semantic_encoder='siglip2',
               semantic_image_size=[512,384], model_channels=dict(cfg['model_channels'], semantic=1152),
               direction_weight=dict(eta=ETA, kappa=KAPPA, gamma=GAMMA, r0=r0, quality=1),
               only_change='smooth length/psi direction weights and derived rays/surface proposals',
               decoding='global_mean', sampling_strategy='surface_mixed')
    atomic_json(d/'config.json', cfg)
    sources = ['w_series.py', 'semantic_study.py', 'direction_lookat.py', 'direction_swap_experiment.py',
               'surface_sampling.py', 'geometry.py', 'model.py', 'training.py', 'evaluation.py']
    atomic_json(d/'protocol.json', dict(fold=fold, seed=42, baseline='S2', r0=r0,
        r0_fit='all head views of train split only; no GT; no val/test', r0_count=len(train_norms),
        counts=dict(Counter(r['split'] for r in rows)), GT_in_inputs=False,
        manifest_sha256=file_hash(ds.fold_dir(fold)/'manifest.jsonl'),
        train_ids_sha256=hashlib.sha256('\n'.join(r['sample_id'] for r in training).encode()).hexdigest(),
        source_sha256={'src/cvgte/'+s:file_hash(ds.ROOT/'src/cvgte'/s) for s in sources},
        directions_sha256=file_hash(d/'directions.jsonl'), surface_sha256=file_hash(d/'surface_proposals.npz'),
        max_raw_cached_difference=max_difference, cancellation_fallbacks=sum(x['cancellation_fallback'] for x in audit),
        empty_surface_ray_fraction=float((np.stack(N)==0).mean())))
    print('SETUP_COMPLETE', fold, r0, dict(Counter(r['split'] for r in rows)), flush=True)

@lru_cache(maxsize=4)
def table(fold):
    with np.load(OUT/fold/'surface_proposals.npz') as t:
        return {sid: (g,c,w,n) for sid,g,c,w,n in zip(
            t['sample_id'].tolist(), t['directions'], t['centers'], t['widths'], t['counts'])}


def scene_input(row, fold):
    a = dict(ds.arrays(row['cache_path']))
    g,c,w,n = table(fold)[row['sample_id']]
    a.update(direction_world=g, rays_world=cone_rays(g,5,12).astype(np.float32),
             surface_centers=c, surface_widths=w, surface_counts=n)
    return a


class Dataset(ds.Dataset):
    def __init__(self, rows, fold, labels=None):
        super().__init__(rows, 'W1', labels); self.fold = fold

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
    p=verify(fold); d=OUT/fold/'seed42/W1'; d.mkdir(parents=True,exist_ok=True)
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
        info=dict(state_dict=model.state_dict(),model_arguments=args,variant='W1',fold=fold,seed=SEED,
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
    # Evaluation-only: GT never flows into setup, weights, query generation or training.
    gt={x['sample_id']:x for x in read_jsonl(ds.V2/'evaluation_only.jsonl')}
    records=[]
    for row in rows:
        sid=row['sample_id']; target=ds.valid_point(gt.get(sid,{}).get('target_3d',{}))
        if target is None: continue
        info=dict(sample_id=sid)
        for name in ('S2','W1'):
            if name=='W1': a=scene_input(row,fold)
            else:
                a=ds.scene_input(row,'lookat_psi')
                a['surface_centers'],a['surface_widths'],a['surface_counts']=a3.table()[sid]
            q=queries(a,sid,'surface_mixed',0,SEED,False)[0]
            g=a['direction_world']; eye=a['eye_xyz_m']; scale=float(a['scene_scale_m'])
            v=target-eye; radial=float(np.linalg.norm(v))
            centre=unit(g); ref=np.array([0.,1.,0.])
            if abs(centre@ref)>.99: ref=np.array([1.,0.,0.])
            right=unit(np.cross(centre,ref)); up=np.cross(right,centre)
            forward=float(v@centre)
            inside=forward>0 and max(abs(v@right),abs(v@up))<=forward*np.tan(np.deg2rad(12))
            near=float(np.linalg.norm(q-target,axis=1).min())
            info[name]=dict(direction_error_from_input_eye_deg=angle_deg(g,v),
                gt_inside_square_cone=bool(inside),nearest_all_candidates_raw=near,
                nearest_all_candidates_scale_fraction=near/scale,covered_5pct=bool(near<=.05*scale),
                distance_interval_contains_target=bool(a['distance_interval_m'][0]<=radial<=a['distance_interval_m'][1]))
        records.append(info)
    jsonl(OUT/fold/'evaluation/coverage.jsonl',records)
    return {name:dict(n=len(records),mean_direction_error_deg=float(np.mean([
        x[name]['direction_error_from_input_eye_deg'] for x in records])),
        gt_in_square_cone=float(np.mean([x[name]['gt_inside_square_cone'] for x in records])),
        coverage_5pct_all_candidates=float(np.mean([x[name]['covered_5pct'] for x in records])),
        mean_nearest_all_candidates_raw=float(np.mean([x[name]['nearest_all_candidates_raw'] for x in records])))
        for name in ('S2','W1')}


def evaluate(fold):
    p=verify(fold); out=OUT/fold/'evaluation'; out.mkdir(parents=True,exist_ok=True)
    d=OUT/fold/'seed42/W1'
    assert json.loads((d/'run.json').read_text())['status']=='complete'
    rows=[r for r in ds.rows_for(fold) if r['split']=='test']
    c=torch.load(d/'best.pt',map_location='cpu',weights_only=True)
    model,_,_=ss.build_model(SPEC,SEED)
    assert state_hash(model)==c['initial_state_sha256']
    baseline=ss.OUT/fold/'seed42/A3_siglip2/best.pt'
    b=torch.load(baseline,map_location='cpu',weights_only=True)
    assert b['manifest_sha256']==c['manifest_sha256']==p['manifest_sha256']
    assert b['model_arguments']==c['model_arguments'] and b['init']==c['init']
    model.load_state_dict(c['state_dict']); model=model.cuda().eval()
    preds=ss.predict(model,Dataset(rows,fold),rows)
    ref=read_jsonl(ss.OUT/fold/'seed42/evaluation/predictions_A3_siglip2.jsonl')
    assert [x['sample_id'] for x in ref]==[x['sample_id'] for x in preds]==[x['sample_id'] for x in rows]
    for x in preds:
        if not np.isfinite(x['gaze_xyz']).all(): raise ValueError('nonfinite gaze')
        for v in x['views']:
            if not np.isfinite(v['inout_probability']): raise ValueError('nonfinite in/out')
            if v['distance_2d'] is not None and not np.isfinite(v['distance_2d']): raise ValueError('nonfinite 2D')
    jsonl(out/'predictions_W1.jsonl',preds)
    paired=ds.paired(ref,preds,'distance_3d')
    paired['note']='W1 minus S2; negative improves; frame-level bootstrap, correlated frames'
    result=dict(fold=fold,seed=SEED,metrics={'S2':metrics_for(ref,'raw_calibration_unit'),
        'W1':metrics_for(preds,'raw_calibration_unit')},paired_3d=paired,coverage=coverage(fold,rows),
        prediction_failures=0,paired_all_test_samples=True,
        checkpoints=dict(S2_epoch=b['epoch'],W1_epoch=c['epoch'],W1_val_loss=c['val_loss'],
                         initial_state_sha256=c['initial_state_sha256'],baseline_sha256=file_hash(baseline)),
        units_verified=False)
    atomic_json(out/'metrics.json',result)
    print('EVALUATION_COMPLETE',fold,{k:v['distance_3d']['mean'] for k,v in result['metrics'].items()},flush=True)


def aggregate():
    reports={s:json.loads((OUT/s/'evaluation/metrics.json').read_text()) for s in FOLDS}
    names=('S2','W1')
    keys=('distance_3d','distance_2d_normalized','angle_degrees_using_evaluation_gt_eye','inout_ap')
    def value(m,k): return m[k] if k=='inout_ap' else m[k]['mean']
    macro={n:{k:float(np.mean([value(reports[s]['metrics'][n],k) for s in FOLDS])) for k in keys} for n in names}
    result=dict(status='complete',experiment='W1',seed=SEED,folds=reports,macro=macro,
                caution='One seed only; equal-fold macro, not pooled AP; no test tuning',
                next='Report to user and remind W2; do not start W2 automatically')
    atomic_json(OUT/'summary.json',result)
    text=['# W1：以 S2 为基线的四折方向权重对照','',
          '*四折训练与评价已完成；seed42，每折一次。*','',
          '只改 GaT 方向融合权重；保持 S2 的 SigLIP2、眼点、Pi3X、采样规则、loss 和全局平均解码。','',
          '| 测试场景 | S2 3D(raw) | W1 3D(raw) | 差值 W1−S2 ↓ |',
          '|---|---:|---:|---:|']
    for s in FOLDS:
        a,b=(reports[s]['metrics'][n]['distance_3d']['mean'] for n in names)
        text.append(f'| {s} | {a:.4f} | {b:.4f} | {b-a:+.4f} |')
    text+=['','| 四折平均指标 | S2 | W1 |','|---|---:|---:|']
    for k in keys: text.append(f'| {k} | {macro["S2"][k]:.6f} | {macro["W1"][k]:.6f} |')
    text+=['','候选覆盖为全部候选的诊断，不等同于模型最终可用候选；方向误差以输入眼点到 GT 为基准，和官方 GT 眼点的最终角度指标分开报告。',
           '本轮同时改变长度权重与角度函数，是方向融合模块级对照；不能单独归因于某一项。单 seed 不能据此声称稳定提升。','',
           '下一步：提醒用户讨论并批准 W2（自适应视锥）。W2 完成后提醒 W3：空间/表面采样很重要，尝试全表面、600:600、其他比例，并比较 argmax 与全局平均；之后 W4。']
    (OUT/'report.md').write_text('\n'.join(text)+'\n')
    print(json.dumps(macro),flush=True)


def unit_tests():
    r=np.ones(4)*3; psi=np.array([0,90,120,180])
    alpha,qr,qp=smooth_weights(r,np.cos(np.deg2rad(psi)),3)
    assert np.all(np.diff(qp)<0) and np.isclose(alpha.sum(),1) and np.all(alpha>0)
    delta=1e-5
    for angle in (90,120,160):
        a=smooth_weights([3],[np.cos(np.deg2rad(angle-delta))],3)[2][0]
        b=smooth_weights([3],[np.cos(np.deg2rad(angle+delta))],3)[2][0]
        assert a>b
    assert np.allclose(smooth_weights(r,np.zeros(4),3)[0],.25)
    assert np.allclose(smooth_weights(r*10,np.zeros(4),30)[0],.25)
    a,_,_=smooth_weights([1,10],[0,0],3); assert a[1]>a[0]
    a,_,_=smooth_weights([1e9,1e10],[0,0],3); assert np.allclose(a,.5)
    for bad in ([0,1],[np.nan,1]):
        try: smooth_weights(bad,[0,0],3)
        except ValueError: pass
        else: raise AssertionError('bad evidence accepted')
    print('UNIT_TESTS_PASSED',flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['test','setup','run','evaluate','aggregate'])
    p.add_argument('--fold',choices=FOLDS)
    a=p.parse_args()
    if a.stage=='test': unit_tests()
    elif a.stage=='aggregate': aggregate()
    elif not a.fold: p.error('--fold required')
    elif a.stage=='setup': setup(a.fold)
    elif a.stage=='evaluate': evaluate(a.fold)
    else:
        verify(a.fold); smoke(a.fold); train(a.fold); evaluate(a.fold)


if __name__=='__main__':
    main()
