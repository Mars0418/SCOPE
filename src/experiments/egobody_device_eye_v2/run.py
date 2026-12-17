"""Train the unchanged C0400 scorer; keep EgoBody metres and report centimetres explicitly."""
from __future__ import annotations
import argparse,fcntl,hashlib,json,random,time
from collections import defaultdict
import numpy as np
import torch
from .base import *
from . import inputs as inp
from .protocol import verify_training
from experiments.gaze_mixed400_best3d_v1.run import build_model,loss
from experiments.gaze_mixed400_best3d_v1 import selection
from cvgte.training import seed_everything
from cvgte.w_series import state_hash
from cvgte.evaluation import average_precision
from cvgte.uniform_decode import decode_prediction

def run_dir(fold,seed):return OUT/fold/f'seed{seed}'/'C0400'
def checkpoint(path,value):
    tmp=path.with_name(path.name+'.tmp');torch.save(value,tmp);tmp.replace(path)

def epoch(model,data,order,optimizer=None,progress_path=None,phase='',number=0):
    model.train(optimizer is not None);start=time.time()
    totals=dict(kl_sum=0.,direction_sum=0.,bce_sum=0.,spatial_samples=0,inout_views=0,supervised_samples=0,samples=0,skipped_batches=0)
    ds3=[];ds2=[];labs=[];scores=[]
    for offset in range(0,len(order),8):
        idx=order[offset:offset+8];x,y,_=data.batch(idx,'cuda')
        with torch.set_grad_enabled(optimizer is not None):
            pred=model(x);value,detail=loss(pred,y,x,1.)
            if not torch.isfinite(value):raise RuntimeError('nonfinite loss')
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                if detail['supervised_samples']:
                    value.backward()
                    if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):raise RuntimeError('nonfinite gradient')
                    optimizer.step()
                else:totals['skipped_batches']+=1
        if optimizer is None:
            with torch.no_grad():
                ds3.extend((100*torch.linalg.vector_norm(pred['gaze_xyz_m']-y['target_xyz'],dim=-1))[y['target_valid'].bool()].cpu().tolist())
                ds2.extend(torch.linalg.vector_norm(pred['reprojected_uv']-y['uv'],dim=-1)[y['location_valid'].bool()].cpu().tolist())
                mask=y['inout_valid'].bool();labs.extend(y['inout'][mask].cpu().tolist());scores.extend(pred['inout_probability'][mask].cpu().tolist())
        totals['kl_sum']+=float(detail['kl'])*detail['spatial_samples'];totals['direction_sum']+=float(detail['direction'])*detail['spatial_samples']
        totals['bce_sum']+=float(detail['inout_bce'])*detail['inout_views']
        for key in ['spatial_samples','inout_views','supervised_samples']:totals[key]+=detail[key]
        totals['samples']+=len(idx)
        if progress_path and (offset==0 or (offset//8+1)%100==0):
            save(progress_path,dict(phase=phase,epoch=number,samples=totals['samples'],total=len(order),
                batch_loss=float(value.detach()),seconds=time.time()-start,updated_utc=now()))
            print('BATCH',phase,number,totals['samples'],len(order),float(value.detach()),flush=True)
    totals['kl']=totals.pop('kl_sum')/max(totals['spatial_samples'],1)
    totals['direction']=totals.pop('direction_sum')/max(totals['spatial_samples'],1)
    totals['inout_bce']=totals.pop('bce_sum')/max(totals['inout_views'],1)
    totals['loss']=10*totals['kl']+totals['direction']+totals['inout_bce']
    totals.update(input_samples=len(data.rows),input_abstentions=len(data.rows)-len(order),seconds=time.time()-start)
    if optimizer is None:totals.update(distance_3d_cm=float(np.mean(ds3)) if ds3 else None,
        distance_2d_normalized=float(np.mean(ds2)) if ds2 else None,inout_ap=average_precision(labs,scores),localization_metric_samples=len(ds3))
    return totals

def train(fold,seed):
    p=verify_training();assert fold in p['policy']['folds'] and seed in p['policy']['seeds']
    assert read(OUT/'preflight.json')['status']=='passed'
    assert read(OUT/'preflight.json')['protocol_sha256']==digest(OUT/'protocol.json')
    d=run_dir(fold,seed);d.mkdir(parents=True,exist_ok=True)
    if (d/'run.json').exists() and read(d/'run.json')['status']=='complete':return
    rows_=inp.assigned(fold);tr=[r for r in rows_ if r['split']=='train'];va=[r for r in rows_ if r['split']=='val']
    td=inp.Dataset(tr,fold);vd=inp.Dataset(va,fold);ti=td.usable_indices();vi=vd.usable_indices();assert len(ti) and len(vi)
    model,args,source=build_model('C0400',seed);initial_hash=state_hash(model)
    seed_everything(seed);model=model.cuda();opt=torch.optim.Adam(model.parameters(),lr=1e-4)
    ph=digest(OUT/'protocol.json')
    save(d/'config.json',dict(fold=fold,seed=seed,variant='C0400',policy=p['policy'],model_arguments=args,
        initial_state_sha256=initial_hash,protocol_sha256=ph,prepared_sha256=digest(OUT/'prepared.json'),initialization=source))
    start=time.time();history=[];first=1;best=float('inf');best_loss=float('inf');bad=0
    if (d/'last.pt').exists():
        ck=torch.load(d/'last.pt',map_location='cpu',weights_only=False)
        assert ck['protocol_sha256']==ph and ck['initial_state_sha256']==initial_hash and ck['seed']==seed and ck['fold']==fold
        model.load_state_dict(ck['state_dict']);opt.load_state_dict(ck['optimizer'])
        first=ck['epoch']+1;best=ck['best_3d'];best_loss=ck['best_loss'];bad=ck['bad'];history=ck['history']
        torch.set_rng_state(ck['rng_cpu']);torch.cuda.set_rng_state_all(ck['rng_cuda']);np.random.set_state(ck['rng_numpy']);random.setstate(ck['rng_python'])
    if first==1:
        with torch.no_grad():initial=epoch(model,vd,vi,progress_path=d/'progress.json',phase='initial_validation')
        save(d/'initial_validation.json',dict(epoch=0,val=initial))
    for number in range(first,101):
        if bad>=10:break
        full=np.random.default_rng(seed+number).permutation(len(tr));order=full[np.isin(full,ti)]
        t=epoch(model,td,order,opt,d/'progress.json','train',number)
        with torch.no_grad():v=epoch(model,vd,vi,None,d/'progress.json','validation',number)
        assert np.isfinite(t['loss']) and np.isfinite(v['loss'])
        decision=selection.advance(v,best,bad);best,bad=decision['best'],decision['bad']
        entry=dict(epoch=number,train=t,val=v,seconds=time.time()-start,train_seconds=t['seconds'],val_seconds=v['seconds'],
            full_order_sha256=hashlib.sha256('\n'.join(tr[i]['sample_id'] for i in full).encode()).hexdigest())
        history.append(entry);print('EPOCH',fold,seed,json.dumps(entry),flush=True)
        info=dict(state_dict=model.state_dict(),model_arguments=args,fold=fold,seed=seed,variant='C0400',epoch=number,
            val_loss=v['loss'],val_distance_3d_cm=decision['value'],checkpoint_metric=selection.METRIC,
            initial_state_sha256=initial_hash,protocol_sha256=ph)
        if decision['improved']:checkpoint(d/'best_3d.pt',info)
        if v['loss']<best_loss:best_loss=v['loss'];checkpoint(d/'best_loss.pt',info)
        checkpoint(d/'last.pt',dict(info,optimizer=opt.state_dict(),best_3d=best,best_loss=best_loss,bad=bad,history=history,
            rng_cpu=torch.get_rng_state(),rng_cuda=torch.cuda.get_rng_state_all(),rng_numpy=np.random.get_state(),rng_python=random.getstate()))
        save(d/'history.json',history)
        save(d/'run.json',dict(status='training',fold=fold,seed=seed,epoch=number,best_validation_3d_cm=best,
            bad_epochs=bad,training_samples=len(ti),validation_samples=len(vi),protocol_sha256=ph,updated_utc=now()))
    assert history
    save(d/'run.json',dict(read(d/'run.json'),status='complete',completed_utc=now()))
    del model,opt;torch.cuda.empty_cache()

def summarize(predictions):
    predicted=[r for r in predictions if r['status']=='predicted'];all3=[r['distance_3d_cm'] for r in predicted]
    all2=[v['distance_2d_normalized'] for r in predicted for v in r['views'] if v['distance_2d_normalized'] is not None]
    labels=[v['inout_gt'] for r in predicted for v in r['views']];probs=[v['inout_probability'] for r in predicted for v in r['views']]
    def stat(values):return dict(n=len(values),mean=float(np.mean(values)),median=float(np.median(values))) if values else dict(n=0,mean=None,median=None)
    return dict(input_samples=len(predictions),predicted=len(predicted),abstentions=len(predictions)-len(predicted),
        distance_3d_cm=stat(all3),distance_2d_normalized=stat(all2),inout_ap=average_precision(labels,probs))

def evaluate(fold,seed):
    verify_training();d=run_dir(fold,seed);out=d/'evaluation';out.mkdir(exist_ok=True)
    ck=torch.load(d/'best_3d.pt',map_location='cpu',weights_only=True);history=read(d/'history.json')
    expected=min(history,key=lambda r:r['val']['distance_3d_cm'])
    assert ck['epoch']==expected['epoch'] and ck['val_distance_3d_cm']==expected['val']['distance_3d_cm']
    assert ck['protocol_sha256']==digest(OUT/'protocol.json') and read(d/'run.json')['status']=='complete'
    model,_,_=build_model('C0400',seed);model.load_state_dict(ck['state_dict']);model=model.cuda().eval()
    data=inp.Dataset([r for r in inp.assigned(fold) if r['split']=='test'],fold);active=data.usable_indices();active_set=set(active.tolist())
    predictions={k:{} for k in ['global_mean','argmax']}
    with torch.no_grad():
        for offset in range(0,len(active),8):
            ids=active[offset:offset+8];x,y,sids=data.batch(ids,'cuda');pred=model(x)
            assert torch.isfinite(pred['gaze_xyz_m']).all()
            decoded={name:decode_prediction(pred,x,name,gamma=model.gate_gamma) for name in predictions}
            for name,dec in decoded.items():
                for b,index in enumerate(ids):
                    row=data.rows[int(index)];point=dec['gaze_xyz_m'][b].cpu().numpy()
                    uv=dec['reprojected_uv'][b].cpu().numpy();inout=dec['inout_probability'][b].cpu().numpy()
                    target=y['target_xyz'][b].cpu().numpy();views=[]
                    for j in np.flatnonzero(y['inout_valid'][b].cpu().numpy()):
                        good=bool(y['location_valid'][b,j])
                        views.append(dict(camera=CAMERAS[j],inout_gt=float(y['inout'][b,j]),inout_probability=float(inout[j]),
                            predicted_uv=uv[j].tolist(),distance_2d_normalized=float(np.linalg.norm(uv[j]-y['uv'][b,j].cpu().numpy())) if good else None))
                    predictions[name][row['sample_id']]=dict(sample_id=row['sample_id'],scene=row['scene'],room=row['room'],status='predicted',
                        gaze_xyz_master_m=point.tolist(),distance_3d_cm=float(100*np.linalg.norm(point-target)),views=views)
            if offset%800==0:print('TEST',fold,seed,offset,len(active),flush=True)
    metrics={}
    for name,table in predictions.items():
        ordered=[]
        for i,row in enumerate(data.rows):
            if i not in active_set:
                table[row['sample_id']]=dict(sample_id=row['sample_id'],scene=row['scene'],room=row['room'],status='input_abstention',
                    reason=inp.audit()[row['sample_id']].get('reason','no_supported_candidate'))
            ordered.append(table[row['sample_id']])
        jsonl(out/f'predictions_{name}.jsonl',ordered);metrics[name]=summarize(ordered)
    save(out/'metrics.json',dict(status='complete',fold=fold,seed=seed,selected_checkpoint='best_3d.pt',epoch=ck['epoch'],
        val_distance_3d_cm=ck['val_distance_3d_cm'],metrics=metrics,protocol_sha256=digest(OUT/'protocol.json'),completed_utc=now()))
    del model;torch.cuda.empty_cache()

def aggregate():
    p=verify_training();records=[];missing=[]
    for fold in p['policy']['folds']:
        for seed in p['policy']['seeds']:
            f=run_dir(fold,seed)/'evaluation/metrics.json'
            if not f.exists():missing.append([fold,seed]);continue
            m=read(f);assert m['status']=='complete';records.append(m)
    if missing:save(OUT/'summary.json',dict(status='incomplete',missing=missing));raise RuntimeError('some training/evaluations incomplete')
    summaries={}
    for fold in p['policy']['folds']:
        rs=[r for r in records if r['fold']==fold];numbers=[r['metrics']['global_mean']['distance_3d_cm']['mean'] for r in rs]
        summaries[fold]=dict(mean_3d_cm=float(np.mean(numbers)),population_std_3d_cm=float(np.std(numbers)),seeds=rs)
    macros=[float(np.mean([r['metrics']['global_mean']['distance_3d_cm']['mean'] for r in records if r['seed']==seed and r['fold']!='mixed'])) for seed in p['policy']['seeds']]
    result=dict(status='complete',folds=summaries,loso_macro_3d_cm=dict(seed_values=macros,mean=float(np.mean(macros)),population_std=float(np.std(macros))),
        protocol_sha256=digest(OUT/'protocol.json'),completed_utc=now())
    save(OUT/'summary.json',result)
    lines=['# EgoBody C0400 无扰动训练结果','',f"划分口径：{p['policy']['grouping']}；seed {p['policy']['seeds']}；混合划分与留场景结果分别报告。",'',
        '| 划分／测试场景 | 3D 误差 cm（已选 seed 均值 ± 总体标准差） |','|---|---:|']
    for f,s in summaries.items():lines.append(f"| {f} | {s['mean_3d_cm']:.3f} ± {s['population_std_3d_cm']:.3f} |")
    lines+=['',f"留场景宏平均：{np.mean(macros):.3f} ± {np.std(macros):.3f} cm。",'',
        '完整测试清单保留输入弃权；各折 metrics.json 同时报有效预测数量、弃权数、2D 投影误差和几何 in/out AP。',
        '设备头部位置作为眼点代理，不使用 egocentric 图像或 GT gaze 方向。in/out 来自目标投影是否在图像内，不是人工遮挡标签。']
    (OUT/'report.md').write_text('\n'.join(lines)+'\n')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['task','aggregate']);parser.add_argument('--fold');parser.add_argument('--seed',type=int)
    a=parser.parse_args();torch.set_num_threads(2)
    if a.stage=='aggregate':aggregate();return
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    d=run_dir(a.fold,a.seed);d.mkdir(parents=True,exist_ok=True);save(d/'allocation.json',allocation())
    with (d/'task.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        train(a.fold,a.seed);evaluate(a.fold,a.seed)
if __name__=='__main__':main()
