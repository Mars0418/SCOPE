"""W1 extra seeds: historical W1 algorithm, separate outputs and resumable RNG."""
import argparse, hashlib, json, time, random, shutil
from pathlib import Path
import numpy as np
import torch
from . import w_series as w1
from .w_series import ds,ss,SPEC,FOLDS,jsonl,state_hash,scene_input
from .surface_sampling import queries
from .training import read_jsonl,atomic_json,file_hash,seed_everything,run_epoch,loss_parameters
from .model import self_supervised_loss
from .evaluation import metrics_for
OUT=ds.ROOT/'outputs/W1_extra_seeds_v1'
SEED=43

def verify(fold):
    p=w1.verify(fold)
    lock=json.loads((OUT/'source_hashes.json').read_text())
    for rel,digest in lock.items():
        assert file_hash(ds.ROOT/rel)==digest, 'Locked W1 source changed: '+rel
    return p

def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    sources={}
    for fold in FOLDS: sources.update(w1.verify(fold)['source_sha256'])
    sources['src/cvgte/w1_extra_seeds.py']=file_hash(Path(__file__))
    sources['src/cvgte/direction_swap_4fold.py']=file_hash(ds.ROOT/'src/cvgte/direction_swap_4fold.py')
    lock=OUT/'source_hashes.json'
    if lock.exists(): assert json.loads(lock.read_text())==sources
    else:
        for rel in sources:
            dest=OUT/'source_snapshot'/rel;dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(ds.ROOT/rel,dest)
        atomic_json(lock,sources)
    atomic_json(OUT/'protocol.json',dict(training_seeds=[43,44,45],existing_seed=42,
        historical= str(w1.OUT),formal_runs=12,eye='historical RetinaFace/fallback',
        cone='historical square +/-12',candidate_jitter=True,
        seed_controls=['initialization','epoch order','candidate jitter'],
        parent_protocol_sha256={f:file_hash(w1.OUT/f/'protocol.json') for f in FOLDS},
        source_sha256=sources))

def compatibility():
    global SEED
    SEED=42;report=[]
    for fold in FOLDS:
        verify(fold)
        rows=[r for r in ds.rows_for(fold) if r['split']=='train'][:3]
        labels=ds.train_labels()
        new=Dataset(rows,fold,labels);old=w1.Dataset(rows,fold,labels)
        for epoch,jitter in [(0,False),(1,True)]:
            new.set_epoch(epoch,jitter);old.set_epoch(epoch,jitter)
            x,y,ids=new.batch(range(len(rows)),'cuda');a,b,ref=old.batch(range(len(rows)),'cuda')
            assert ids==ref and x.keys()==a.keys() and y.keys()==b.keys()
            assert all(torch.equal(x[k],a[k]) for k in x)
            assert all(torch.equal(y[k],b[k]) for k in y)
        model,_,_=ss.build_model(SPEC,42)
        ck=torch.load(w1.OUT/fold/'seed42/W1/best.pt',map_location='cpu',weights_only=True)
        assert state_hash(model)==ck['initial_state_sha256']
        model=model.cuda()
        optimizer=torch.optim.Adam(model.parameters(),lr=1e-4)
        losses=[]
        for _ in range(5):
            optimizer.zero_grad();loss,_=self_supervised_loss(model(x),y,**loss_parameters(ds.configuration(fold)))
            assert torch.isfinite(loss);loss.backward()
            assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
            optimizer.step();losses.append(float(loss.detach()))
        assert losses[-1]<losses[0]
        report.append(dict(fold=fold,input_and_labels_bitwise_equal=True,
            initial_state_matches_historical_seed42=True,losses=losses))
        del model,optimizer,x,y,a,b;torch.cuda.empty_cache()
    atomic_json(OUT/'preflight.json',dict(status='passed',folds=report))
    print('W1_EXTRA_PREFLIGHT_PASSED',flush=True)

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

def train(fold):
    p=verify(fold); d=OUT/fold/f'seed{SEED}/W1'; d.mkdir(parents=True,exist_ok=True)
    if (d/'run.json').exists() and json.loads((d/'run.json').read_text())['status']=='complete': return
    assert json.loads((OUT/'preflight.json').read_text())['status']=='passed'
    cfg=ds.configuration(fold); atomic_json(d/'config.json',dict(cfg,seed=SEED,protocol_sha256=file_hash(OUT/'protocol.json'))); rows=ds.rows_for(fold); labels=ds.train_labels()
    trrows=[r for r in rows if r['split']=='train']; varows=[r for r in rows if r['split']=='val']
    td,vd=Dataset(trrows,fold,labels),Dataset(varows,fold,labels)
    model,args,src=ss.build_model(SPEC,SEED); initial_hash=state_hash(model)
    seed_everything(SEED); model=model.cuda()
    opt=torch.optim.Adam(model.parameters(),lr=cfg['optimizer']['learning_rate'])
    best=float('inf'); bad=0; history=[]; first=1; start=time.time()
    if (d/'last.pt').exists():
        c=torch.load(d/'last.pt',map_location='cpu',weights_only=False)
        assert c['initial_state_sha256']==initial_hash and c['protocol_sha256']==file_hash(OUT/'protocol.json')
        model.load_state_dict(c['state_dict']); opt.load_state_dict(c['optimizer'])
        best,bad,history,first=c['best'],c['bad'],c['history'],c['epoch']+1
        torch.set_rng_state(c['rng_cpu']);torch.cuda.set_rng_state_all(c['rng_cuda'])
        np.random.set_state(c['rng_numpy']);random.setstate(c['rng_python'])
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
            manifest_sha256=p['manifest_sha256'],protocol_sha256=file_hash(OUT/'protocol.json'))
        if va['loss']<best:
            best,bad=va['loss'],0
            torch.save(info,d/'best.pt.tmp'); (d/'best.pt.tmp').replace(d/'best.pt')
        else: bad+=1
        torch.save(dict(info,optimizer=opt.state_dict(),best=best,bad=bad,history=history,rng_cpu=torch.get_rng_state(),rng_cuda=torch.cuda.get_rng_state_all(),rng_numpy=np.random.get_state(),rng_python=random.getstate()),d/'last.pt.tmp')
        (d/'last.pt.tmp').replace(d/'last.pt')
        atomic_json(d/'history.json',history)
        atomic_json(d/'run.json',dict(status='training',fold=fold,seed=SEED,epoch=epoch,best_validation_loss=best,
                    train_samples=len(trrows),val_samples=len(varows),initial_state_sha256=initial_hash))
    if not history: raise RuntimeError('empty training')
    r=json.loads((d/'run.json').read_text()); r['status']='complete'; atomic_json(d/'run.json',r)

def evaluate(fold):
    verify(fold);d=OUT/fold/f'seed{SEED}/W1';out=d/'evaluation';out.mkdir(parents=True,exist_ok=True)
    assert json.loads((d/'run.json').read_text())['status']=='complete'
    c=torch.load(d/'best.pt',map_location='cpu',weights_only=True)
    model,_,_=ss.build_model(SPEC,SEED);assert state_hash(model)==c['initial_state_sha256']
    model.load_state_dict(c['state_dict']);model=model.cuda().eval()
    rows=[r for r in ds.rows_for(fold) if r['split']=='test']
    preds=ss.predict(model,Dataset(rows,fold),rows)
    assert [p['sample_id'] for p in preds]==[r['sample_id'] for r in rows]
    assert all(np.isfinite(p['gaze_xyz']).all() for p in preds)
    jsonl(out/'predictions_W1.jsonl',preds)
    atomic_json(out/'metrics.json',dict(status='complete',fold=fold,seed=SEED,
        metrics=metrics_for(preds,'cm'),epoch=c['epoch'],val_loss=c['val_loss'],
        protocol_sha256=c['protocol_sha256'],all_test_ids_preserved=True))
    print('W1_EXTRA_EVALUATED',fold,SEED,flush=True)

def aggregate():
    keys=('distance_3d','distance_2d_normalized','angle_degrees_using_evaluation_gt_eye','inout_ap')
    reports={};macros={}
    for seed in [42,43,44,45]:
        reports[seed]={}
        for fold in FOLDS:
            p=(w1.OUT/fold/'evaluation/metrics.json') if seed==42 else (OUT/fold/f'seed{seed}/W1/evaluation/metrics.json')
            r=json.loads(p.read_text());reports[seed][fold]=r['metrics']['W1'] if seed==42 else r['metrics']
        macros[seed]={k:float(np.mean([r[k] if k=='inout_ap' else r[k]['mean'] for r in reports[seed].values()])) for k in keys}
    stats={k:dict(mean=float(np.mean([m[k] for m in macros.values()])),std_population=float(np.std([m[k] for m in macros.values()])),std_sample=float(np.std([m[k] for m in macros.values()],ddof=1))) for k in keys}
    atomic_json(OUT/'summary.json',dict(status='complete',seeds=[42,43,44,45],macro_by_seed=macros,statistics=stats,fold_metrics=reports))
    lines=['# W1 四 seed','', '| seed | 四折平均 3D cm ↓ |','|---|---:|']
    lines += [f'| {s} | {m["distance_3d"]:.4f} |' for s,m in macros.items()]
    lines += ['',f'四 seed 均值 {stats["distance_3d"]["mean"]:.4f} cm；总体标准差 {stats["distance_3d"]["std_population"]:.4f} cm。']
    (OUT/'report.md').write_text('\n'.join(lines)+'\n')

def main():
    global SEED
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','preflight','task','aggregate'])
    p.add_argument('--fold',choices=FOLDS);p.add_argument('--seed',type=int,choices=[43,44,45],default=43)
    a=p.parse_args();SEED=a.seed
    if a.stage=='prepare':prepare()
    elif a.stage=='preflight':compatibility()
    elif a.stage=='aggregate':aggregate()
    else:
        if not a.fold:p.error('--fold required')
        import fcntl
        d=OUT/a.fold/f'seed{SEED}/W1';d.mkdir(parents=True,exist_ok=True)
        with (d/'task.lock').open('w') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            train(a.fold);evaluate(a.fold)
if __name__=='__main__':main()
