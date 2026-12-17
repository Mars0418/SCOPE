"""GaT-token main-method LOSO; training/evaluation identical to reference v1.

Inputs and protocol differ from the frozen reference driver; Eq.17 uses an
equivalent stable ROI softmax. Teacher selection precedes binding/preflight.
"""
import argparse
import fcntl
import hashlib
import json
import math
import os
import random
import time

import numpy as np
import torch

from experiments.selfmvgte_paper_v2.model import Decoder
from .gat_loso_objective import loss, target_distribution
from experiments.selfmvgte_paper_v2.common import ROOT,atomic,digest
from . import gat_loso_inputs as inputs
from .gat_loso_protocol import OUT,SEEDS,POLICY,freeze,verify,prohibit_gaze_GT
from .splits import SCENES


def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)


def state_hash(model):
    h=hashlib.sha256()
    for k,v in model.state_dict().items():
        h.update(k.encode());h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def save(path,content):
    temp=path.with_suffix('.pt.tmp');torch.save(content,temp);temp.replace(path)


def epoch(model,dataset,order,optimizer=None,collect=False):
    model.train(optimizer is not None)
    sums=dict(kl=0.,bce=0.,spatial=0,views=0,samples=0)
    predictions={}
    for start in range(0,len(order),8):
        x,y,ids=dataset.batch(order[start:start+8])
        assert set(y)=={'pseudo_uv','pseudo_location_valid','pseudo_inout','pseudo_inout_valid'}
        with torch.set_grad_enabled(optimizer is not None):
            p=model(x);value,detail=loss(p,x,y,'pseudo')
            assert torch.isfinite(value),('nonfinite_loss',ids)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                if detail['supervised_samples']:
                    value.backward()
                    assert all(a.grad is None or torch.isfinite(a.grad).all() for a in model.parameters())
                    optimizer.step()
        sums['kl']+=detail['kl']*detail['spatial_samples'];sums['bce']+=detail['inout_bce']*detail['inout_views']
        sums['spatial']+=detail['spatial_samples'];sums['views']+=detail['inout_views'];sums['samples']+=len(ids)
        if collect:
            assert optimizer is None
            for i,sid in enumerate(ids):
                assert sid not in predictions
                predictions[sid]=dict(gaze_xyz_m=p['gaze_xyz_m'][i].cpu().tolist(),
                    estimated_eye_xyz_m=inputs.geometry(sid)['eye_xyz_m'].tolist(),
                    reprojected_uv_undistorted=p['reprojected_uv'][i].cpu().tolist(),
                    inout_probability=p['inout_probability'][i].cpu().tolist())
    kl=sums['kl']/max(1,sums['spatial']);bce=sums['bce']/max(1,sums['views'])
    return dict(loss=10*kl+bce,kl=kl,inout_bce=bce,samples=sums['samples'],spatial_samples=sums['spatial'],
                inout_views=sums['views']),predictions


def preflight():
    with prohibit_gaze_GT():
        freeze();seed_all(17)
        # This must fail before even attempting to open a GT file.
        try:
            (ROOT/'outputs/mvgt_preprocessed_full_v2/evaluation_only.jsonl').read_text()
        except RuntimeError as e:
            assert 'prohibited' in str(e)
        else:
            raise AssertionError('GT I/O guard failed')
        records=[]
        for fold in SCENES:
            d=inputs.Dataset(fold,'train',42)
            try:
                inputs.Dataset(fold,'test')
            except AssertionError:
                pass
            else:
                raise AssertionError('test dataset allowed during training')
            model=Decoder().cuda();model.eval()
            x,y,ids=d.batch(np.arange(4))
            # Detect an accidental fallback to the original teacher's cache.
            for j,sid in enumerate(ids):
                frozen=inputs.load_labels()[sid]
                for key in y:
                    expected=torch.as_tensor(frozen[key],dtype=y[key].dtype,device=y[key].device)
                    assert torch.equal(y[key][j],expected),('wrong_teacher_labels',sid,key)
            with torch.no_grad():
                p=model(x);v0,detail=loss(p,x,y,'pseudo')
                target,good=target_distribution(p['uv'],p['delta'],p['valid'],y['pseudo_uv'],y['pseudo_location_valid'])
                assert torch.isfinite(target).all()
                assert torch.allclose(target[good].sum(-1),torch.ones_like(target[good].sum(-1)),atol=1e-6)
            assert torch.isfinite(v0) and detail['supervised_samples']>0
            assert torch.allclose(p['probabilities'].sum(-1),torch.ones(len(ids),device='cuda'),atol=1e-5)
            expected=(x['query_xyz_m']*p['probabilities'][...,None]).sum(1)
            assert torch.allclose(expected,p['gaze_xyz_m'])
            # Compare independent numpy support against actual torch projection
            # on all selected samples, including jittered points.
            for j,sid in enumerate(ids):
                expected_support=inputs.support_count(inputs.geometry(sid),x['query_xyz_m'][j].cpu().numpy())
                assert expected_support==int(p['valid'][j].any(0).sum()),(sid,expected_support,int(p['valid'][j].any(0).sum()))
            opt=torch.optim.Adam(model.parameters(),lr=1e-4)
            for _ in range(8):
                opt.zero_grad(set_to_none=True);p=model(x);value,detail=loss(p,x,y,'pseudo');value.backward()
                assert all(v.grad is None or torch.isfinite(v.grad).all() for v in model.parameters())
                opt.step()
            with torch.no_grad():
                p=model(x);v1,_=loss(p,x,y,'pseudo')
            assert float(v1)<float(v0),(fold,float(v0),float(v1))
            records.append(dict(fold=fold,samples=ids,loss_before=float(v0),loss_after=float(v1),
                finite_gradients=True,expectation_decoder=True,independent_support_equal=True,
                bound_teacher_labels_verified=True,target_normalization_verified=True))
            del x,y,p,model,opt;torch.cuda.empty_cache()
        # All bound/mask cases were checked at input construction, not filtered
        # using supervision. Freeze completion records for the training DAG.
        result=dict(status='passed',protocol_sha256=digest(OUT/'protocol.json'),GT_IO_guard_verified=True,
            input_support_cases=2150*3,tests=records)
        from .metrics import self_check
        self_check()
        atomic(OUT/'preflight.json',result)
    print('LOSO_PREFLIGHT_PASSED',json.dumps(result),flush=True)


def train(fold,seed):
    with prohibit_gaze_GT():
        verify()
        check=json.loads((OUT/'preflight.json').read_text())
        protocol=digest(OUT/'protocol.json')
        assert check['status']=='passed' and check['protocol_sha256']==protocol
        d=OUT/fold/f'seed{seed}';d.mkdir(parents=True,exist_ok=True)
        if (d/'training_complete.json').exists():return
        seed_all(seed);model=Decoder();initial=state_hash(model);model=model.cuda()
        config=dict(fold=fold,seed=seed,protocol_sha256=protocol,initial_state_sha256=initial,
            selection='minimum validation pseudo loss, earliest tie',policy=POLICY)
        if (d/'config.json').exists():assert json.loads((d/'config.json').read_text())==config
        else:atomic(d/'config.json',config)
        td=inputs.Dataset(fold,'train',seed);vd=inputs.Dataset(fold,'val',seed)
        optimizer=torch.optim.Adam(model.parameters(),lr=1e-4)
        history=[];first=1;best=math.inf;bad=0;elapsed=0.
        if (d/'last.pt').exists():
            ck=torch.load(d/'last.pt',map_location='cpu',weights_only=False)
            assert ck['config']==config
            model.load_state_dict(ck['state_dict']);optimizer.load_state_dict(ck['optimizer'])
            history=ck['history'];first=ck['epoch']+1;best=ck['best'];bad=ck['bad'];elapsed=history[-1]['seconds']
            torch.set_rng_state(ck['cpu_rng']);torch.cuda.set_rng_state_all(ck['cuda_rng'])
            np.random.set_state(ck['numpy_rng']);random.setstate(ck['python_rng'])
            del ck
        else:
            val,_=epoch(model,vd,np.arange(len(vd.rows)));atomic(d/'initial_validation.json',val)
        started=time.time()
        for e in range(first,101):
            if bad>=10:break
            td.epoch=e;td.jitter=True
            order=np.random.default_rng(seed+e).permutation(len(td.rows))
            torch.cuda.synchronize();t=time.perf_counter()
            training,_=epoch(model,td,order,optimizer)
            torch.cuda.synchronize();train_s=time.perf_counter()-t;t=time.perf_counter()
            validation,_=epoch(model,vd,np.arange(len(vd.rows)))
            torch.cuda.synchronize();val_s=time.perf_counter()-t
            improved=validation['loss']<best
            best=min(best,validation['loss']);bad=0 if improved else bad+1
            record=dict(epoch=e,train=training,val=validation,improved=improved,patience_used=bad,
                train_seconds=train_s,val_seconds=val_s,seconds=elapsed+time.time()-started,
                order_sha256=hashlib.sha256(order.tobytes()).hexdigest())
            history.append(record)
            ck=dict(config=config,epoch=e,state_dict=model.state_dict(),validation=validation)
            if improved:save(d/'best_loss.pt',ck)
            save(d/'last.pt',dict(ck,optimizer=optimizer.state_dict(),history=history,best=best,bad=bad,
                cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),numpy_rng=np.random.get_state(),python_rng=random.getstate()))
            atomic(d/'history.json',history);atomic(d/'progress.json',record)
            print('LOSO_EPOCH',fold,seed,json.dumps(record),flush=True)
        selected=min(history,key=lambda r:r['val']['loss'])
        ck=torch.load(d/'best_loss.pt',map_location='cpu',weights_only=False)
        assert ck['epoch']==selected['epoch'] and ck['validation']==selected['val']
        atomic(d/'training_complete.json',dict(status='complete',epochs=len(history),selected_epoch=ck['epoch'],
            checkpoint_sha256=digest(d/'best_loss.pt'),protocol_sha256=protocol,no_GT_file_access=True,
            stop_reason='validation_pseudo_loss_patience10' if bad>=10 else 'max100'))


def evaluate(fold,seed):
    verify()
    d=OUT/fold/f'seed{seed}'
    complete=json.loads((d/'training_complete.json').read_text())
    assert complete['status']=='complete' and complete['checkpoint_sha256']==digest(d/'best_loss.pt')
    assert complete['protocol_sha256']==digest(OUT/'protocol.json')
    if (d/'evaluation.json').exists():
        existing=json.loads((d/'evaluation.json').read_text())
        assert existing['checkpoint_sha256']==complete['checkpoint_sha256'];return
    ck=torch.load(d/'best_loss.pt',map_location='cpu',weights_only=False)
    model=Decoder().cuda();model.load_state_dict(ck['state_dict']);model.eval()
    test=inputs.Dataset(fold,'test',seed,evaluation=True)
    with prohibit_gaze_GT():
        objective,pred=epoch(model,test,np.arange(len(test.rows)),collect=True)
    # Training and checkpoint selection are now immutable; GT is read here.
    gtpath=ROOT/'outputs/mvgt_preprocessed_full_v2/evaluation_only.jsonl'
    gt={r['sample_id']:r for r in map(json.loads,gtpath.read_text().splitlines())}
    from .metrics import evaluate as score
    result=score(test.rows,pred,gt)
    atomic(d/'predictions.json',pred)
    atomic(d/'scored_predictions.json',result.pop('predictions'))
    result.update(status='complete',fold=fold,seed=seed,checkpoint='best_loss.pt',epoch=ck['epoch'],
        checkpoint_sha256=digest(d/'best_loss.pt'),protocol_sha256=digest(OUT/'protocol.json'),
        GT_sha256=digest(gtpath),pseudo_test_objective=objective,validation=ck['validation'])
    atomic(d/'evaluation.json',result)
    print('LOSO_EVALUATION',fold,seed,json.dumps(result),flush=True)


def report():
    from .metrics import TARGETS,aggregate
    verify();groups=[];missing=[];per_run=[]
    for seed in SEEDS:
        folds=[];pooled=[]
        for fold in SCENES:
            d=OUT/fold/f'seed{seed}'
            if not (d/'evaluation.json').exists():missing.append(f'{fold}_s{seed}');continue
            e=json.loads((d/'evaluation.json').read_text())
            assert e['checkpoint_sha256']==digest(d/'best_loss.pt') and e['protocol_sha256']==digest(OUT/'protocol.json')
            folds.append(e['pooled']);pooled+=json.loads((d/'scored_predictions.json').read_text())
            per_run.append(dict(fold=fold,seed=seed,selected_epoch=e['epoch'],**e['pooled']))
        if len(folds)==4:
            groups.append(dict(seed=seed,macro={k:float(np.mean([f[k] for f in folds])) for k in TARGETS},pooled=aggregate(pooled)))
    table={k:dict(mean=float(np.mean([r['macro'][k] for r in groups])),std=float(np.std([r['macro'][k] for r in groups])))
           for k in TARGETS} if groups else {}
    result=dict(status='complete' if not missing else 'partial',completed=len(per_run),expected=8,missing=missing,
        reference=POLICY['published_reference'],per_run=per_run,per_seed=groups,table=table,
        scope=POLICY['scope'],protocol_sha256=digest(OUT/'protocol.json'))
    atomic(OUT/'report/summary.json',result)
    print('LOSO_REPORT',json.dumps(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','preflight','task','evaluate','report'])
    p.add_argument('--fold',choices=SCENES);p.add_argument('--seed',type=int,choices=SEEDS)
    args=p.parse_args();torch.set_num_threads(2)
    if args.stage in ['preflight','task','evaluate']:
        assert os.environ.get('NUMPY_MADVISE_HUGEPAGE')=='0','launch main-method jobs with NUMPY_MADVISE_HUGEPAGE=0'
        assert not np.core.multiarray._get_madvise_hugepage(),'NumPy huge-page advice remained enabled'
    if args.stage=='prepare':
        with prohibit_gaze_GT():inputs.prepare()
    elif args.stage=='preflight':preflight()
    elif args.stage=='report':report()
    else:
        assert args.fold and args.seed
        d=OUT/args.fold/f'seed{args.seed}';d.mkdir(parents=True,exist_ok=True)
        with (d/'task.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if args.stage=='task':train(args.fold,args.seed)
            evaluate(args.fold,args.seed)
