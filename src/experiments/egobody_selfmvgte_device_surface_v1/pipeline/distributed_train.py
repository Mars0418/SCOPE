"""Eight ranks per baseline, preserving the reference GLOBAL batch of eight.

Single-GPU model/data/train stay immutable. DDP averages parameter gradients,
therefore each rank scales its locally summed KL/BCE by world/global-valid-count.
Trailing ranks use explicitly zero-weight dummies; metrics never count dummies.
"""
import argparse
import copy
import fcntl
import hashlib
import json
import math
import os
import random
import time
import traceback
from datetime import timedelta
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from cvgte.evaluation import average_precision
from .common import OUT,MANIFEST,COUNTS,atomic,read_json,digest,now,extraction_signature
from .data import Dataset
from .model import Decoder,decode,loss as reference_loss,targets,DECODE_MODES
from . import train as reference

GLOBAL_BATCH=8

def setup(device='cuda'):
    rank=int(os.environ.get('RANK','0'));world=int(os.environ.get('WORLD_SIZE','1'));local=int(os.environ.get('LOCAL_RANK','0'))
    if world<2:raise RuntimeError('use torchrun with at least two ranks; task requires eight')
    if device=='cuda':
        if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('GPU distributed work requires Slurm allocation')
        # Conv1d must use the same IEEE FP32 policy for batch-eight reference
        # and one-sample-per-rank DDP verification/training.
        torch.backends.cudnn.allow_tf32=False
        torch.cuda.set_device(local);dev=torch.device('cuda',local);backend='nccl'
    else:dev=torch.device('cpu');backend='gloo'
    dist.init_process_group(backend=backend,timeout=timedelta(minutes=20))
    torch.set_num_threads(2)
    return rank,world,local,dev

def precision_flags():
    return dict(torch_version=torch.__version__,cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
                matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
                float32_matmul_precision=torch.get_float32_matmul_precision(),
                cudnn_benchmark=torch.backends.cudnn.benchmark,
                deterministic_algorithms=torch.are_deterministic_algorithms_enabled())

def broadcast(value,rank):
    values=[value if rank==0 else None];dist.broadcast_object_list(values,src=0);return values[0]

def ddp_model(model,device):
    return DDP(model,device_ids=[device.index] if device.type=='cuda' else None,broadcast_buffers=False,gradient_as_bucket_view=True)

def masked_global_loss(pred,x,y,mode,active,world):
    """Exact global valid-item means, including ranks with no valid labels."""
    q,good=targets(pred,x,y,mode)
    active=torch.as_tensor(active,device=q.device,dtype=torch.bool).reshape(-1)
    good=good&active
    mask=y['pseudo_inout_valid'].bool()&x['view_available'].bool()&active[:,None]
    each=(q*(q.clamp_min(1e-12).log()-pred['log_probabilities'])).sum(-1)
    kl_sum=each[good].sum()
    bce_sum=F.binary_cross_entropy(pred['inout_probability'][mask].clamp(1e-6,1-1e-6),
                                 y['pseudo_inout'][mask].float(),reduction='sum')
    local_counts=torch.tensor([int(good.sum()),int(mask.sum()),int((good|mask.any(-1)).sum())],device=q.device,dtype=torch.float64)
    global_counts=local_counts.clone();dist.all_reduce(global_counts,op=dist.ReduceOp.SUM)
    # Anchor both heads even when this rank has no KL/BCE. This produces exact
    # zero gradients for absent terms and keeps DDP's reducer in sync.
    anchor=(pred['log_probabilities'].sum()+pred['inout_probability'].sum())*0
    value=world*(10*kl_sum/global_counts[0].clamp_min(1).to(kl_sum.dtype)+
                 bce_sum/global_counts[1].clamp_min(1).to(bce_sum.dtype))+anchor
    detail=dict(kl_sum=float(kl_sum.detach()),bce_sum=float(bce_sum.detach()),
                spatial=int(local_counts[0]),views=int(local_counts[1]),supervised=int(local_counts[2]),
                global_supervised=int(global_counts[2]))
    return value,detail

def rng_state(device):
    return dict(python=random.getstate(),numpy=np.random.get_state(),cpu=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state(device) if device.type=='cuda' else None)

def restore_rng(state,device):
    random.setstate(state['python']);np.random.set_state(state['numpy']);torch.set_rng_state(state['cpu'])
    if device.type=='cuda':torch.cuda.set_rng_state(state['cuda'],device)

def gather_objects(value,rank,world):
    gathered=[None]*world if rank==0 else None
    dist.gather_object(value,gathered,dst=0)
    return gathered

def train_epoch(model,data,order,optimizer,rank,world,device,d,epoch,config_hash):
    order=np.asarray(order,dtype=np.int64)
    if world!=GLOBAL_BATCH:raise RuntimeError('training_requires_eight_ranks_for_global_batch8')
    if not np.array_equal(np.sort(order),np.arange(len(data))):raise RuntimeError('global_epoch_coverage_mismatch')
    started=time.monotonic();model.train();sums=np.zeros(7,np.float64);steps=math.ceil(len(order)/GLOBAL_BATCH)
    for step,start in enumerate(range(0,len(order),GLOBAL_BATCH),1):
        position=start+rank;active=position<len(order);index=order[position] if active else order[0]
        x,y,ids=data.batch([index],device=device)
        pred=model(x);value,detail=masked_global_loss(pred,x,y,data.mode,[active],world)
        if not torch.isfinite(value):raise RuntimeError('nonfinite_distributed_loss:'+','.join(ids))
        optimizer.zero_grad(set_to_none=True);value.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
            raise RuntimeError('nonfinite_distributed_gradient:'+','.join(ids))
        if detail['global_supervised']:optimizer.step()
        sums+=np.array([detail['kl_sum'],detail['bce_sum'],detail['spatial'],detail['views'],int(active),
                        detail['supervised'],int(not detail['global_supervised'] and rank==0)],np.float64)
        if step==1 or step%100==0 or step==steps:
            progress=dict(status='running',phase='train',epoch=epoch,global_step=step,global_steps=steps,
                          samples=min(start+GLOBAL_BATCH,len(data)),total=len(data),seconds=time.monotonic()-started,
                          config_sha256=config_hash,updated_utc=now(),rank=rank)
            atomic(d/f'progress_rank{rank:02d}.json',progress)
            if rank==0:
                atomic(d/'progress.json',progress);print('PROGRESS',data.mode,json.dumps(progress),flush=True)
    total=torch.tensor(sums,device=device,dtype=torch.float64);dist.all_reduce(total);a=total.cpu().numpy()
    seconds=torch.tensor(time.monotonic()-started,device=device,dtype=torch.float64);dist.all_reduce(seconds,op=dist.ReduceOp.MAX)
    if int(a[4])!=len(data):raise RuntimeError('distributed_train_missing_or_duplicate_samples')
    kl=a[0]/max(1,a[2]);bce=a[1]/max(1,a[3])
    return dict(loss=float(10*kl+bce),kl=float(kl),inout_bce=float(bce),samples=int(a[4]),spatial_samples=int(a[2]),
                inout_views=int(a[3]),supervised_samples=int(a[5]),zero_supervision_batches=int(a[6]),
                seconds=float(seconds),input_samples=len(data),input_failures=0,global_steps=steps)

def evaluate(model,data,rank,world,device,d,phase,epoch,config_hash,prediction_path=None):
    """Unequal-length shards bypass DDP forward; no padding or duplicated IDs."""
    module=model.module if isinstance(model,DDP) else model;module.eval();started=time.monotonic()
    order=np.arange(len(data),dtype=np.int64)[rank::world]
    modes=DECODE_MODES if prediction_path else ('global_mean',)
    measured={name:dict(d3=[],d2=[],angle=[],initial=[],truth=[],scores=[]) for name in modes}
    sums=np.zeros(6,np.float64);out=None;shard=None;tmp=None
    if prediction_path:
        prediction_path=Path(prediction_path);prediction_path.parent.mkdir(parents=True,exist_ok=True)
        shard=prediction_path.with_name(prediction_path.stem+f'.rank{rank:02d}.jsonl')
        tmp=shard.with_name(shard.name+'.tmp.'+str(os.getpid()));out=tmp.open('w')
    try:
        with torch.no_grad():
            for start in range(0,len(order),GLOBAL_BATCH):
                chosen=order[start:start+GLOBAL_BATCH];x,y,ids=data.batch(chosen,device=device)
                pred=module(x);value,detail=reference_loss(pred,x,y,data.mode)
                if not torch.isfinite(value):raise RuntimeError('nonfinite_evaluation_loss')
                sums+=np.array([detail['kl']*detail['spatial_samples'],detail['inout_bce']*detail['inout_views'],
                                detail['spatial_samples'],detail['inout_views'],len(ids),detail['supervised_samples']],np.float64)
                m3=y['target_valid'].bool();m2=y['location_valid'].bool();mi=y['inout_valid'].bool()
                target=y['target_xyz'].double();eye=x['eye_xyz_m'].double();reference_direction=target-eye
                initial,initial_good=reference.angle_degrees(x['direction_world'].double(),reference_direction)
                per_sample=[dict(sample_id=sid,status='predicted',target_xyz_m=target[i].cpu().tolist(),
                    eye_proxy_xyz_m=eye[i].cpu().tolist(),initial_angle_degrees=float(initial[i]) if initial_good[i] else None,
                    decodes={}) for i,sid in enumerate(ids)] if out else None
                for name in modes:
                    dec=decode(pred,x,name);points=dec['gaze_xyz_m'].double()
                    e3=torch.linalg.vector_norm(points-target,dim=-1)*100
                    e2=torch.linalg.vector_norm(dec['reprojected_uv'].double()-y['uv'].double(),dim=-1)
                    angular,angular_good=reference.angle_degrees(points-eye,reference_direction)
                    row=measured[name];row['d3'].extend(e3[m3].cpu().tolist());row['d2'].extend(e2[m2].cpu().tolist())
                    row['angle'].extend(angular[m3&angular_good].cpu().tolist());row['initial'].extend(initial[m3&initial_good].cpu().tolist())
                    row['truth'].extend(y['inout'][mi].cpu().tolist());row['scores'].extend(dec['inout_probability'][mi].cpu().tolist())
                    if out:
                        for i in range(len(ids)):
                            per_sample[i]['decodes'][name]=dict(gaze_xyz_m=points[i].cpu().tolist(),distance_3d_cm=float(e3[i]) if m3[i] else None,
                                angle_degrees=float(angular[i]) if m3[i]&angular_good[i] else None,
                                reprojected_uv=dec['reprojected_uv'][i].cpu().tolist(),inout_probability=dec['inout_probability'][i].cpu().tolist(),
                                distance_2d_normalized=[float(e2[i,j]) if m2[i,j] else None for j in range(5)])
                if out:
                    for row in per_sample:out.write(json.dumps(row,allow_nan=False)+'\n')
                if start==0 or (start//GLOBAL_BATCH+1)%100==0 or start+GLOBAL_BATCH>=len(order):
                    progress=dict(status='running',phase=phase,epoch=epoch,rank=rank,samples=min(start+GLOBAL_BATCH,len(order)),
                                  total=len(order),global_total=len(data),seconds=time.monotonic()-started,config_sha256=config_hash,updated_utc=now())
                    atomic(d/f'progress_rank{rank:02d}.json',progress)
                    if rank==0:atomic(d/'progress.json',progress)
        if out:out.flush();out.close();out=None;tmp.replace(shard)
    finally:
        if out:out.close()
    gathered=gather_objects(dict(sums=sums.tolist(),measured=measured,ids=[data.rows[int(i)]['sample_id'] for i in order],
                                seconds=time.monotonic()-started),rank,world)
    result=None
    if rank==0:
        all_ids=[sid for part in gathered for sid in part['ids']]
        expected=[row['sample_id'] for row in data.rows]
        if len(all_ids)!=len(expected) or len(set(all_ids))!=len(all_ids) or set(all_ids)!=set(expected):
            raise RuntimeError('evaluation_shards_do_not_cover_exactly_once')
        a=np.asarray([part['sums'] for part in gathered]).sum(0);kl=a[0]/max(1,a[2]);bce=a[1]/max(1,a[3])
        summaries={}
        for name in modes:
            rows={key:[value for part in gathered for value in part['measured'][name][key]] for key in measured[name]}
            summaries[name]=dict(distance_3d_cm=reference.stats(rows['d3']),distance_2d_normalized=reference.stats(rows['d2']),
                angle_degrees=reference.stats(rows['angle']),initial_angle_degrees=reference.stats(rows['initial']),
                inout_ap=float(average_precision(rows['truth'],rows['scores'])) if rows['truth'] else None,inout_views=len(rows['truth']))
        g=summaries['global_mean']
        result=dict(loss=float(10*kl+bce),kl=float(kl),inout_bce=float(bce),samples=int(a[4]),spatial_samples=int(a[2]),
            inout_views=int(a[3]),supervised_samples=int(a[5]),seconds=max(p['seconds'] for p in gathered),
            input_samples=len(data),input_failures=0,decodes=summaries,distance_3d_cm=g['distance_3d_cm']['mean'],
            distance_2d_normalized=g['distance_2d_normalized']['mean'],inout_ap=g['inout_ap'],angle_degrees=g['angle_degrees']['mean'],
            initial_angle_degrees=g['initial_angle_degrees']['mean'],localization_metric_samples=g['distance_3d_cm']['n'])
        if prediction_path:
            by_id={}
            for r in range(world):
                path=prediction_path.with_name(prediction_path.stem+f'.rank{r:02d}.jsonl')
                with path.open() as stream:
                    for line in stream:
                        record=json.loads(line);sid=record['sample_id']
                        if sid in by_id:raise RuntimeError('duplicate_prediction:'+sid)
                        by_id[sid]=record
            if set(by_id)!=set(expected):raise RuntimeError('incomplete_prediction_files')
            temporary=prediction_path.with_name(prediction_path.name+'.tmp.'+str(os.getpid()))
            with temporary.open('w') as stream:
                for sid in expected:stream.write(json.dumps(by_id[sid],allow_nan=False)+'\n')
            temporary.replace(prediction_path)
    return broadcast(result,rank)

def synthetic_batch(count,device):
    g=torch.Generator().manual_seed(417)
    K=torch.tensor([[200.,0,224],[0,200,224],[0,0,1]]).repeat(count,5,1,1)
    RT=torch.cat([torch.eye(3),torch.zeros(3,1)],1).repeat(count,5,1,1)
    views=torch.ones(count,5,dtype=torch.bool);views[::2,3:]=False
    points=torch.zeros(count,24,3);points[:,:,2]=torch.linspace(.5,4.,24)
    x=dict(semantic=torch.randn(count,5,1024,4,4,generator=g)*.1,depth_m=torch.ones(count,5,16,16)*2,
        depth_valid=torch.ones(count,5,16,16,dtype=torch.bool),K=K,RT=RT,image_hw=torch.ones(count,5,2)*448,
        scene_scale_m=torch.ones(count)*4,eye_xyz_m=torch.tensor([[0.,0.,.2]]).repeat(count,1),
        direction_world=torch.tensor([[0.,0.,1.]]).repeat(count,1),view_available=views,head_available=views,query_xyz_m=points)
    x['semantic'][~views]=0;x['depth_m'][~views]=0;x['depth_valid'][~views]=False
    valid=views.clone();valid[0]=False
    inout_valid=views.clone()
    if count>1:inout_valid[1]=False
    target_valid=torch.ones(count,dtype=torch.bool);target_valid[0]=False
    y=dict(target_xyz=torch.tensor([[0.,0.,2.]]).repeat(count,1),target_valid=target_valid,uv=torch.ones(count,5,2)*.5,
        location_valid=views,inout=views.float(),inout_valid=views,pseudo_uv=torch.ones(count,5,2)*.5,
        pseudo_location_valid=valid,pseudo_inout=views.float(),pseudo_inout_valid=inout_valid)
    return {k:v.to(device) for k,v in x.items()},{k:v.to(device) for k,v in y.items()}

def numerical_check(rank,world,device,real_pilot=False):
    """Compare actual reduced DDP gradients against reference full-batch loss."""
    results=[]
    cases=[('synthetic_full',world),('synthetic_partial1',1)]
    if world>3:cases.append(('synthetic_partial3',3))
    snapshot=rng_state(device);probe=torch.rand(8,device=device);restore_rng(snapshot,device)
    if not torch.equal(probe,torch.rand(8,device=device)):raise RuntimeError('rank_rng_restore_failed')
    if real_pilot:cases.append(('real_pilot',world))
    for mode in ('pseudo','gt3d'):
        for label,count in cases:
            reference.seed_all(42);base=Decoder(5).to(device);initial=reference.state_hash(base)
            model=ddp_model(base,device)
            ref=copy.deepcopy(model.module) if rank==0 else None
            if label=='real_pilot':
                from .inputs import pilot_rows
                rows=[r for r in pilot_rows() if r['split']=='train']
                if not rows:raise RuntimeError('no_train_pilot_rows')
                # Repeated PILOT examples only test numerical batching; never
                # count this check as training, validation, or dataset coverage.
                data=Dataset('train',mode,42,rows=rows);data.epoch=1;data.jitter=True
                indices=[i%len(data) for i in range(count)];x,y,_=data.batch(indices,device=device)
            else:x,y=synthetic_batch(count,device)
            active=rank<count;index=rank if active else 0
            localx={k:v[index:index+1] for k,v in x.items()};localy={k:v[index:index+1] for k,v in y.items()}
            pred=model(localx);value,detail=masked_global_loss(pred,localx,localy,mode,[active],world);value.backward()
            total=value.detach().double()/world;dist.all_reduce(total)
            result=None
            if rank==0:
                try:
                    reference_pred=ref(x);expected,reference_detail=reference_loss(reference_pred,x,y,mode)
                    expected.backward()
                    loss_error=None
                    try:torch.testing.assert_close(total,expected.detach().double(),rtol=2e-5,atol=2e-5)
                    except AssertionError as exc:loss_error=str(exc)
                    maximum=0.;relative_norm=0.;difference_squared=0.;reference_squared=0.
                    gradient_failures=[];gradient_diagnostics=[]
                    for (name,a),(name2,b) in zip(model.module.named_parameters(),ref.named_parameters()):
                        if name!=name2:raise RuntimeError('parameter_order_mismatch')
                        da=torch.zeros_like(a) if a.grad is None else a.grad;db=torch.zeros_like(b) if b.grad is None else b.grad
                        # Preserve the original tolerances, but collect every
                        # parameter's diagnostics before deciding pass/fail.
                        try:torch.testing.assert_close(da,db,rtol=2e-4,atol=3e-6,msg=lambda text:name+': '+text)
                        except AssertionError as exc:gradient_failures.append(dict(parameter=name,error=str(exc)))
                        gradient_diagnostics.append(dict(parameter=name,elements=da.numel(),
                            mismatched_elements=int((~torch.isclose(da,db,rtol=2e-4,atol=3e-6)).sum()),
                            maximum_absolute_error=float((da-db).abs().max()),
                            reference_l2=float(torch.linalg.vector_norm(db)),
                            difference_l2=float(torch.linalg.vector_norm(da-db))))
                        maximum=max(maximum,float((da-db).abs().max()))
                        reference_norm=float(torch.linalg.vector_norm(db))
                        if reference_norm>1e-6:relative_norm=max(relative_norm,float(torch.linalg.vector_norm(da-db))/reference_norm)
                        difference_squared+=float((da.double()-db.double()).square().sum())
                        reference_squared+=float(db.double().square().sum())
                    result=dict(status='failed' if loss_error or gradient_failures else 'passed',
                                case=label,mode=mode,global_examples=count,world_size=world,
                                loss_error=loss_error,gradient_failures=gradient_failures,
                                gradient_diagnostics=gradient_diagnostics,
                                reference_loss=float(expected.detach()),ddp_loss=float(total),maximum_gradient_absolute_error=maximum,
                                maximum_nonnegligible_parameter_gradient_relative_error=relative_norm,
                                global_gradient_relative_error=math.sqrt(difference_squared/max(reference_squared,1e-30)),initial_state_sha256=initial,
                                counts=reference_detail)
                except Exception as exc:result=dict(status='failed',case=label,mode=mode,error=str(exc))
            result=broadcast(result,rank);results.append(result)
            if result['status']!='passed':
                if rank==0:
                    atomic(OUT/('ddp_diagnostics_'+os.environ.get('SLURM_JOB_ID','local')+'.json'),
                           dict(status='failed',cases=results,precision_flags=precision_flags(),
                                source_sha256=digest(__file__),completed_utc=now()))
                raise RuntimeError('distributed_equivalence_failed:'+json.dumps(result))
            del model,ref,base,pred
            if device.type=='cuda':torch.cuda.empty_cache()
    return dict(status='passed',world_size=world,cases=results,real_pilot=real_pilot,
                global_batch_preserved=True,partial_batch_uses_zero_weight_dummies=True,rank_rng_restore_verified=True,
                precision_flags=precision_flags())

def distributed_code_hashes():
    return dict(reference.code_hashes(),distributed_train=digest(__file__))

def distributed_gate():
    gate=reference.training_gate()
    path=OUT/'ddp_preflight.json';receipt=read_json(path)
    if receipt.get('status')!='passed' or receipt.get('world_size')!=8 or receipt.get('device')!='cuda' or receipt.get('real_pilot') is not True:
        raise RuntimeError('eight_GPU_real_pilot_numerical_preflight_required')
    if receipt.get('protocol_sha256')!=gate['protocol_sha256'] or receipt.get('extraction_signature')!=gate['extraction_signature']:
        raise RuntimeError('DDP_preflight_protocol_or_inputs_changed')
    if receipt.get('code_sha256')!=distributed_code_hashes():
        raise RuntimeError('DDP_preflight_training_sources_changed')
    if not receipt.get('slurm_job_id'):
        raise RuntimeError('DDP_preflight_missing_Slurm_provenance')
    return dict(gate,ddp_preflight_sha256=digest(path),ddp_verification_job_id=receipt['slurm_job_id'])

def save_verification_receipt(result,world,device,real_pilot):
    if result.get('status')!='passed' or world!=8 or device.type!='cuda' or not real_pilot:
        return False
    protocol_sha=digest(OUT/'protocol.json');signature=extraction_signature()
    if read_json(OUT/'protocol.json').get('extraction_signature')!=signature:
        raise RuntimeError('verification_extraction_protocol_changed')
    receipt=dict(result,device='cuda',protocol_sha256=protocol_sha,extraction_signature=signature,
                 code_sha256=distributed_code_hashes(),slurm_job_id=os.environ['SLURM_JOB_ID'],
                 completed_utc=now())
    atomic(OUT/'ddp_preflight.json',receipt)
    return True

def task(mode,seed,rank,world,device):
    if world!=8 or device.type!='cuda' or seed!=42 or mode not in ('pseudo','gt3d'):
        raise RuntimeError('authorized_training_requires_pseudo_or_gt3d_seed42_eight_cuda_ranks')
    payload=None
    if rank==0:
        try:payload=dict(status='passed',gate=distributed_gate())
        except Exception as exc:payload=dict(status='failed',error=str(exc))
    payload=broadcast(payload,rank)
    if payload['status']!='passed':raise RuntimeError(payload['error'])
    gate=payload['gate']
    d=OUT/'runs_ddp'/mode/f'seed{seed}';d.mkdir(parents=True,exist_ok=True)
    reference.seed_all(seed);base=Decoder(5).to(device);initial=reference.state_hash(base);model=ddp_model(base,device)
    optimizer=torch.optim.Adam(model.parameters(),lr=1e-4)
    config=None
    if rank==0:
        config=dict(mode=mode,seed=seed,policy=reference.POLICY,initial_state_sha256=initial,
                    precision_flags=precision_flags(),**gate,
            code_sha256=distributed_code_hashes(),counts=COUNTS,
            label_manifest_sha256={split:digest(MANIFEST/(split+'.jsonl')) for split in COUNTS},
            distributed=dict(world_size=8,global_batch=8,train_examples_per_rank=1,gradient_reduction='world_scaled_global_valid_means',
                             eval_padding=False,resume='completed_epoch_boundary',partial_batch='zero_weight_dummies'),
            trainable_parameters=sum(p.numel() for p in model.parameters()))
        if (d/'config.json').exists() and read_json(d/'config.json')!=config:raise RuntimeError('resume_configuration_changed')
        atomic(d/'config.json',config)
    config=broadcast(config,rank);config_hash=hashlib.sha256(json.dumps(config,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    already=None
    if rank==0 and (d/'evaluation.json').exists():
        prior=read_json(d/'evaluation.json')
        if prior.get('status')=='complete' and prior.get('config_sha256')==config_hash:already=prior
    already=broadcast(already,rank)
    if already:return already
    td=Dataset('train',mode,seed);vd=Dataset('val',mode,seed)
    if len(td)!=COUNTS['train'] or len(vd)!=COUNTS['val']:raise RuntimeError('official_train_val_count_mismatch')
    history=[];best3=bestloss=math.inf;bad=0;first=1;elapsed=0.
    if (d/'last.pt').exists():
        ck=torch.load(d/'last.pt',map_location='cpu',weights_only=False)
        if ck['config_sha256']!=config_hash or ck['config']!=config:raise RuntimeError('checkpoint_configuration_changed')
        model.module.load_state_dict(ck['state_dict']);optimizer.load_state_dict(ck['optimizer'])
        history=ck['history'];first=ck['epoch']+1;best3=ck['best3'];bestloss=ck['bestloss'];bad=ck['bad']
        restore_rng(ck['rng_by_rank'][rank],device);elapsed=history[-1]['seconds'];del ck
    else:
        initial_result=evaluate(model,vd,rank,world,device,d,'initial_validation',0,config_hash)
        if rank==0:atomic(d/'initial_validation.json',dict(metrics=initial_result,config_sha256=config_hash))
    started=time.monotonic()
    for epoch in range(first,101):
        if bad>=10:break
        td.epoch=epoch;td.jitter=True;order=np.random.default_rng(seed+epoch).permutation(len(td))
        train=train_epoch(model,td,order,optimizer,rank,world,device,d,epoch,config_hash)
        val=evaluate(model,vd,rank,world,device,d,'validation',epoch,config_hash)
        if not math.isfinite(val['distance_3d_cm']) or not math.isfinite(val['loss']):raise RuntimeError('invalid_validation_metric')
        improved=val['distance_3d_cm']<best3;improved_loss=val['loss']<bestloss
        best3=min(best3,val['distance_3d_cm']);bestloss=min(bestloss,val['loss']);bad=0 if improved else bad+1
        order_hash=hashlib.sha256('\n'.join(td.rows[int(i)]['sample_id'] for i in order).encode()).hexdigest()
        entry=dict(epoch=epoch,train=train,val=val,train_seconds=train['seconds'],val_seconds=val['seconds'],
            seconds=elapsed+time.monotonic()-started,patience_used=bad,improved_3d=improved,order_sha256=order_hash,
            config_sha256=config_hash,global_steps_completed=epoch*math.ceil(len(td)/8),completed_utc=now())
        history.append(entry);states=gather_objects(rng_state(device),rank,world)
        if rank==0:
            ck=dict(config=config,config_sha256=config_hash,epoch=epoch,state_dict=model.module.state_dict(),val=val)
            if improved:reference.save_checkpoint(d/'best_3d.pt',ck)
            if improved_loss:reference.save_checkpoint(d/'best_loss.pt',ck)
            reference.save_checkpoint(d/'last.pt',dict(ck,optimizer=optimizer.state_dict(),history=history,best3=best3,
                bestloss=bestloss,bad=bad,rng_by_rank=states,global_steps_completed=entry['global_steps_completed']))
            atomic(d/'history.json',history)
            atomic(d/'run.json',dict(status='training',epoch=epoch,best_validation_3d_cm=best3,bad_epochs=bad,
                seconds=entry['seconds'],config_sha256=config_hash,updated_utc=now()))
            print('EPOCH',mode,seed,json.dumps(entry,allow_nan=False),flush=True)
        dist.barrier()
    if not history:raise RuntimeError('training_finished_without_epoch')
    selection={name:min(history,key=lambda e:e['val'][metric])['epoch'] for name,metric in [('best_3d','distance_3d_cm'),('best_loss','loss')]}
    frozen=None
    if rank==0:
        frozen=dict(status='complete',selection=selection,config_sha256=config_hash,epochs=len(history),
            stop_reason='patience_3d' if bad>=10 else 'max_epochs',completed_utc=now(),checkpoints={name:digest(d/(name+'.pt')) for name in selection})
        atomic(d/'training_complete.json',frozen)
    frozen=broadcast(frozen,rank)
    test=Dataset('test',mode,seed,evaluation=True)
    if len(test)!=COUNTS['test']:raise RuntimeError('official_test_count_mismatch')
    results={};by_epoch={}
    for name,epoch in selection.items():
        ck=torch.load(d/(name+'.pt'),map_location='cpu',weights_only=False)
        if ck['epoch']!=epoch or ck['config_sha256']!=config_hash:raise RuntimeError('selected_checkpoint_mismatch')
        out=d/'evaluation'/name;out.mkdir(parents=True,exist_ok=True)
        if epoch in by_epoch:
            other=by_epoch[epoch];record=dict(status='complete',selection=name,epoch=epoch,test=results[other]['test'],validation=ck['val'],
                config_sha256=config_hash,predictions=str(d/'evaluation'/other/'predictions.jsonl'),
                predictions_sha256=results[other]['predictions_sha256'],reused_identical_epoch=other,completed_utc=now())
        else:
            model.module.load_state_dict(ck['state_dict']);prediction=out/'predictions.jsonl'
            result=evaluate(model,test,rank,world,device,d,'test_'+name,epoch,config_hash,prediction)
            if result['samples']!=COUNTS['test'] or result['localization_metric_samples']!=COUNTS['test']:raise RuntimeError('incomplete_test_coverage')
            checksum=digest(prediction) if rank==0 else None;checksum=broadcast(checksum,rank)
            record=dict(status='complete',selection=name,epoch=epoch,test=result,validation=ck['val'],config_sha256=config_hash,
                predictions=str(prediction),predictions_sha256=checksum,completed_utc=now());by_epoch[epoch]=name
        if rank==0:atomic(out/'metrics.json',record)
        results[name]=record
    summary=dict(status='complete',mode=mode,seed=seed,default_checkpoint='best_3d',default_decode='global_mean',
        config_sha256=config_hash,training=frozen,checkpoints=results,completed_utc=now())
    if rank==0:
        atomic(d/'evaluation.json',summary)
        atomic(d/'run.json',dict(status='complete',epoch=history[-1]['epoch'],best_validation_3d_cm=best3,
            config_sha256=config_hash,stop_reason=frozen['stop_reason'],completed_utc=now()))
        print('COMPLETE',mode,seed,json.dumps({k:v['test']['distance_3d_cm'] for k,v in results.items()}),flush=True)
    return summary

def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['verify','task']);p.add_argument('--mode',choices=['pseudo','gt3d'])
    p.add_argument('--seed',type=int,default=42);p.add_argument('--device',choices=['cpu','cuda'],default='cuda');p.add_argument('--real-pilot',action='store_true')
    a=p.parse_args();rank,world,local,device=setup(a.device)
    if rank==0:print('PRECISION_FLAGS',json.dumps(precision_flags()),flush=True)
    lock=None
    try:
        if a.stage=='verify':
            result=numerical_check(rank,world,device,a.real_pilot)
            if rank==0:result['persistent_receipt_written']=save_verification_receipt(result,world,device,a.real_pilot)
        else:
            if not a.mode:p.error('--mode required for task')
            d=OUT/'runs_ddp'/a.mode/f'seed{a.seed}';d.mkdir(parents=True,exist_ok=True)
            if rank==0:
                lock=(d/'task.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            dist.barrier();result=task(a.mode,a.seed,rank,world,device)
        if rank==0:print(json.dumps(result,indent=2,allow_nan=False),flush=True)
    except Exception as exc:
        if a.stage=='task' and a.mode:
            atomic(OUT/'runs_ddp'/a.mode/f'seed{a.seed}'/f'failure_rank{rank:02d}.json',
                dict(status='failed',rank=rank,error=str(exc),traceback=traceback.format_exc(),failed_utc=now()))
        raise
    finally:
        if lock:lock.close()
        dist.destroy_process_group()
if __name__=='__main__':main()
