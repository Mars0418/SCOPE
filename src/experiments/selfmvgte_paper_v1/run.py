import argparse
import fcntl
import hashlib
import json
import math
import random
import time
import numpy as np
import torch
from cvgte.evaluation import average_precision
from .common import OUT,VARIANTS,SEEDS,atomic,digest
from .protocol import verify,POLICY
from .data import Dataset
from .model import Decoder,decode,loss

def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)

def state_hash(model):
    h=hashlib.sha256()
    for k,v in model.state_dict().items():h.update(k.encode());h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()

def save(path,value):
    tmp=path.with_suffix('.pt.tmp');torch.save(value,tmp);tmp.replace(path)

def run_epoch(model,data,order,optimizer=None,collect=False):
    model.train(optimizer is not None)
    sums=dict(kl=0.,bce=0.,spatial=0,views=0,samples=0)
    d3=[];d2=[];truth=[];scores=[];records=[]
    for start in range(0,len(order),8):
        x,y,ids=data.batch(order[start:start+8])
        with torch.set_grad_enabled(optimizer is not None):
            p=model(x);value,detail=loss(p,x,y,VARIANTS[data.variant]['supervision'])
            assert torch.isfinite(value),'nonfinite_loss'
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                if detail['supervised_samples']:
                    value.backward()
                    assert all(a.grad is None or torch.isfinite(a.grad).all() for a in model.parameters()),'nonfinite_gradient'
                    optimizer.step()
        sums['kl']+=detail['kl']*detail['spatial_samples'];sums['bce']+=detail['inout_bce']*detail['inout_views']
        sums['spatial']+=detail['spatial_samples'];sums['views']+=detail['inout_views'];sums['samples']+=len(ids)
        if optimizer is None:
            m3=y['target_valid'].bool();m2=y['location_valid'].bool();mi=y['inout_valid'].bool()
            err3=torch.linalg.vector_norm(p['gaze_xyz_m'].double()-y['target_xyz'].double(),dim=-1)*100
            err2=torch.linalg.vector_norm(p['reprojected_uv'].double()-y['uv'].double(),dim=-1)
            d3.extend(err3[m3].cpu().tolist());d2.extend(err2[m2].cpu().tolist())
            truth.extend(y['inout'][mi].cpu().tolist());scores.extend(p['inout_probability'][mi].cpu().tolist())
            if collect:
                peak=decode(p,x,argmax=True)
                for i,sid in enumerate(ids):
                    records.append(dict(sample_id=sid,gaze_xyz_m=p['gaze_xyz_m'][i].cpu().tolist(),
                        distance_3d_cm=float(err3[i]) if m3[i] else None,
                        inout_probability=p['inout_probability'][i].cpu().tolist(),
                        reprojected_uv=p['reprojected_uv'][i].cpu().tolist(),
                        argmax_xyz_m=peak['gaze_xyz_m'][i].cpu().tolist()))
    kl=sums['kl']/max(1,sums['spatial']);bce=sums['bce']/max(1,sums['views'])
    result=dict(loss=10*kl+bce,kl=kl,inout_bce=bce,samples=sums['samples'],spatial_samples=sums['spatial'],inout_views=sums['views'])
    if optimizer is None:
        assert d3 and d2
        result.update(distance_3d_cm=float(np.mean(d3)),distance_2d_normalized=float(np.mean(d2)),
                      inout_ap=average_precision(truth,scores),localization_metric_samples=len(d3))
    return result,records

def task(variant,seed):
    verify();spec=VARIANTS[variant];teacher=spec['teacher']
    check=json.loads((OUT/f'preflight_{teacher}.json').read_text());assert check['status']=='passed'
    protocol_hash=digest(OUT/'protocol.json');assert check['protocol_sha256']==protocol_hash
    teacher_hash=digest(OUT/'teacher/pseudo.jsonl') if teacher=='gat_token' else None
    d=OUT/'mixed'/f'seed{seed}'/variant;d.mkdir(parents=True,exist_ok=True)
    if (d/'evaluation.json').exists():return
    seed_all(seed);model=Decoder();initial_hash=state_hash(model);model=model.cuda()
    optimizer=torch.optim.Adam(model.parameters(),lr=1e-4)
    config=dict(variant=variant,seed=seed,factors=spec,policy=POLICY,initial_state_sha256=initial_hash,
                protocol_sha256=protocol_hash,teacher_pseudo_sha256=teacher_hash,trainable_parameters=sum(p.numel() for p in model.parameters()))
    if (d/'config.json').exists():assert json.loads((d/'config.json').read_text())==config
    atomic(d/'config.json',config)
    td=Dataset('train',variant,seed);vd=Dataset('val',variant,seed)
    history=[];best3=bestloss=math.inf;bad=0;first=1;elapsed=0
    if (d/'last.pt').exists():
        ck=torch.load(d/'last.pt',map_location='cpu',weights_only=False)
        assert ck['config']==config
        model.load_state_dict(ck['state_dict']);optimizer.load_state_dict(ck['optimizer'])
        history=ck['history'];first=ck['epoch']+1;best3=ck['best3'];bestloss=ck['bestloss'];bad=ck['bad']
        torch.set_rng_state(ck['cpu_rng']);torch.cuda.set_rng_state_all(ck['cuda_rng']);np.random.set_state(ck['numpy_rng']);random.setstate(ck['python_rng'])
        elapsed=history[-1]['seconds'];del ck
    else:
        result,_=run_epoch(model,vd,np.arange(len(vd.rows)));atomic(d/'initial_validation.json',result)
    start=time.time()
    for epoch in range(first,101):
        if bad>=10:break
        td.epoch=epoch;td.jitter=True
        order=np.random.default_rng(seed+epoch).permutation(len(td.rows))
        torch.cuda.synchronize();t=time.perf_counter()
        train,_=run_epoch(model,td,order,optimizer)
        torch.cuda.synchronize();train_s=time.perf_counter()-t;t=time.perf_counter()
        val,_=run_epoch(model,vd,np.arange(len(vd.rows)))
        torch.cuda.synchronize();val_s=time.perf_counter()-t
        assert math.isfinite(val['distance_3d_cm']) and math.isfinite(val['loss'])
        improved=val['distance_3d_cm']<best3;improved_loss=val['loss']<bestloss
        best3=min(best3,val['distance_3d_cm']);bestloss=min(bestloss,val['loss']);bad=0 if improved else bad+1
        history.append(dict(epoch=epoch,train=train,val=val,train_seconds=train_s,val_seconds=val_s,
                            seconds=elapsed+time.time()-start,patience_used=bad,improved_3d=improved,
                            order_sha256=hashlib.sha256(order.tobytes()).hexdigest()))
        ck=dict(config=config,epoch=epoch,state_dict=model.state_dict(),val=val)
        if improved:save(d/'best_3d.pt',ck)
        if improved_loss:save(d/'best_loss.pt',ck)
        save(d/'last.pt',dict(ck,optimizer=optimizer.state_dict(),history=history,best3=best3,bestloss=bestloss,bad=bad,
            cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),numpy_rng=np.random.get_state(),python_rng=random.getstate()))
        atomic(d/'history.json',history);atomic(d/'run.json',dict(status='training',epoch=epoch,best_validation_3d_cm=best3,seconds=history[-1]['seconds']))
        print('EPOCH',variant,seed,json.dumps(history[-1]),flush=True)
    ck=torch.load(d/'best_3d.pt',map_location='cpu',weights_only=False)
    assert ck['epoch']==min(history,key=lambda h:h['val']['distance_3d_cm'])['epoch']
    model.load_state_dict(ck['state_dict'])
    test=Dataset('test',variant,seed,evaluation=True)
    result,records=run_epoch(model,test,np.arange(len(test.rows)),collect=True)
    assert len(records)==215
    (d/'test_predictions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
    atomic(d/'evaluation.json',dict(status='complete',variant=variant,seed=seed,checkpoint='best_3d.pt',epoch=ck['epoch'],
                                   validation=ck['val'],test=result,config=config))
    atomic(d/'run.json',dict(status='complete',epoch=history[-1]['epoch'],best_validation_3d_cm=best3,
                            stop_reason='patience_3d' if bad>=10 else 'max_epochs',seconds=history[-1]['seconds']))
    print('COMPLETE',variant,seed,json.dumps(result),flush=True)

def aggregate():
    import csv
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    records=[];missing=[];table=[]
    report=OUT/'report';report.mkdir(exist_ok=True)
    with PdfPages(report/'training_curves.pdf') as pdf:
        for v,spec in VARIANTS.items():
            group=[];fig,axes=plt.subplots(2,3,figsize=(15,8));fig.suptitle(v+' '+str(spec))
            for seed in SEEDS:
                d=OUT/'mixed'/f'seed{seed}'/v
                if not (d/'evaluation.json').exists():missing.append(f'{v}_s{seed}');continue
                e=json.loads((d/'evaluation.json').read_text());h=json.loads((d/'history.json').read_text());group.append(e)
                records.append(dict(variant=v,seed=seed,epoch=e['epoch'],**e['test'],mean_epoch_seconds=float(np.mean([x['train_seconds']+x['val_seconds'] for x in h]))))
                for ax,(split,key) in zip(axes.flat,[('train','loss'),('val','loss'),('val','distance_3d_cm'),('train','kl'),('val','inout_bce'),('val','inout_ap')]):
                    ax.plot([x['epoch'] for x in h],[x[split][key] for x in h],label=f'seed{seed}');ax.set_title(split+' '+key);ax.set_xlabel('epoch');ax.grid(alpha=.25)
            if group:
                for ax in axes.flat:ax.legend()
                pdf.savefig(fig);fig.savefig(report/f'{v}.png',dpi=150,bbox_inches='tight')
                result=dict(variant=v,**spec,seeds=len(group))
                for key in ['distance_3d_cm','distance_2d_normalized','inout_ap']:
                    a=[e['test'][key] for e in group];result[key+'_mean']=float(np.mean(a));result[key+'_std']=float(np.std(a))
                table.append(result)
            plt.close(fig)
    for name,data in [('per_seed.csv',records),('table.csv',table)]:
        if data:
            with (report/name).open('w') as f:
                writer=csv.DictWriter(f,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
    atomic(report/'summary.json',dict(completed=len(records),expected=8,missing=missing,table=table))
    print('REPORT',len(records),'/8')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['task','preflight','aggregate']);p.add_argument('--variant',choices=VARIANTS)
    p.add_argument('--seed',type=int,choices=SEEDS);p.add_argument('--teacher',choices=['original','gat_token'],default='original');a=p.parse_args();torch.set_num_threads(2)
    if a.stage=='aggregate':aggregate()
    elif a.stage=='preflight':
        from .checks import preflight
        preflight(a.teacher)
    else:
        assert a.variant and a.seed
        d=OUT/'mixed'/f'seed{a.seed}'/a.variant;d.mkdir(parents=True,exist_ok=True)
        with (d/'task.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);task(a.variant,a.seed)
