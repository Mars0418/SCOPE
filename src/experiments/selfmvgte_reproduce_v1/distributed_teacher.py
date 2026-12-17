"""Data-parallel GF continuation with global batch60 and loss-equivalent grads.

Run via torchrun, on allocated devices only. The selected one-epoch source probe
is immutable. Remaining GF epochs write a separate reproduction checkpoint set.
The mixed GF/VAT phase is intentionally not commissioned by this entry point.
"""
import argparse
import contextlib
import copy
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from experiments.selfmvgte_paper_v2.common import ROOT,atomic,digest
from experiments.selfmvgte_paper_v2 import teacher as old
from . import source_probe as probe

BASE=ROOT/'outputs/selfmvgte_reproduce_v1/distributed_teacher_v1'


def setup():
    rank=int(os.environ['RANK']);local=int(os.environ['LOCAL_RANK']);world=int(os.environ['WORLD_SIZE'])
    torch.cuda.set_device(local);torch.set_num_threads(2)
    dist.init_process_group('nccl')
    return rank,local,world


class FeatureDecoder(nn.Module):
    def __init__(self,model):
        super().__init__();self.model=model
    def forward(self,features,boxes,direction):
        return self.model.from_features(features,boxes,direction)


def gradient_smoke(rank,world):
    """Independent serial reference; unequal local batch sizes and denominators.

    This uses a small network to test the global reduction/accumulation math,
    plus a real teacher forward/backward to test the architecture's DDP graph.
    """
    torch.manual_seed(934)
    net=nn.Sequential(nn.Linear(7,11),nn.Tanh(),nn.Linear(11,2)).cuda()
    reference=copy.deepcopy(net)
    ddp=DDP(net,device_ids=[torch.cuda.current_device()])
    # 2*world+1 gives unequal counts; some chunks have no localization labels.
    n=2*world+1
    x=torch.linspace(-1,1,n*7,device='cuda').reshape(n,7)
    y=torch.linspace(.1,.9,n*2,device='cuda').reshape(n,2)
    mask=(torch.arange(n,device='cuda')%3)!=0
    ids=list(range(rank,n,world))
    for i,j in enumerate(ids):
        sync=ddp.no_sync() if i<len(ids)-1 else contextlib.nullcontext()
        with sync:
            out=ddp(x[j:j+1])
            loc=((out[:,0]-y[j:j+1,0])**2).sum()*mask[j]*world/int(mask.sum())
            cls=F.binary_cross_entropy_with_logits(out[:,1],y[j:j+1,1],reduction='sum')*world/n
            (10*loc+cls).backward()
    out=reference(x)
    scalar=10*((out[:,0]-y[:,0])**2)[mask].mean()+F.binary_cross_entropy_with_logits(out[:,1],y[:,1])
    scalar.backward()
    worst=max(float((a.grad-b.grad).abs().max()) for a,b in zip(net.parameters(),reference.parameters()))
    assert worst<2e-5,worst
    opt=torch.optim.Adam(net.parameters(),lr=1e-4);refopt=torch.optim.Adam(reference.parameters(),lr=1e-4)
    opt.step();refopt.step()
    assert max(float((a-b).abs().max()) for a,b in zip(net.parameters(),reference.parameters()))<2e-6
    del ddp,net,reference,opt,refopt
    dist.barrier()
    model,transform,gat=probe.build(probe.SPECS['T02'])
    ds=probe.TrainSource(transform,gat.transform,probe.SPECS['T02'])
    ids=[rank*2,rank*2+1]
    images,boxes,crops,heat,inside=next(iter(torch.utils.data.DataLoader(ds,batch_sampler=[ids],num_workers=0)))
    wrapped=DDP(FeatureDecoder(model),device_ids=[torch.cuda.current_device()],broadcast_buffers=False)
    wrapped.train();model.backbone.eval();gat.model.eval()
    with torch.no_grad():
        features=model.backbone(images.cuda());direction=F.normalize(gat.model(crops.cuda())['gaze'][:,0],dim=-1)
    prediction,_=wrapped(features,boxes.tolist(),direction)
    target=F.interpolate(heat[:,None].cuda(),(448,448),mode='bilinear',align_corners=False).squeeze(1)
    value=F.binary_cross_entropy(prediction,target);value.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    assert model.direction_mlp[0].weight.grad.abs().sum()>0
    assert all(p.grad is None for p in model.backbone.parameters())
    scalars=[torch.zeros(1,device='cuda') for _ in range(world)]
    checksum=sum(p.grad.sum() for p in model.parameters() if p.grad is not None).reshape(1)
    dist.all_gather(scalars,checksum)
    assert all(torch.allclose(scalars[0],v,atol=1e-5) for v in scalars)
    if rank==0:
        result=dict(status='passed',world_size=world,unequal_local_counts=True,global_loss_gradient_max_abs_error=worst,
            Adam_update_equal=True,real_teacher_graph=True,frozen_backbone=True,source_sha256=digest(__file__),
            note='Numerical equivalence test disables stochastic layers only in the independent serial gradient check; real teacher graph uses training mode.')
        atomic(BASE/'gradient_preflight.json',result);print('DDP_GRADIENT_PREFLIGHT',json.dumps(result),flush=True)
    dist.barrier()


def distributed_validation(model,gat,dataset,rank,world):
    sub=torch.utils.data.Subset(dataset,list(range(rank,len(dataset),world)))
    local=probe.validate(model,gat,sub)
    assert local['inout_bce'] is None,'This GF driver selects heatmap-only source validation'
    values=torch.tensor([local['samples'],local['location_samples'],
        local['heat_bce']*local['location_samples'],local['mean_l2']*local['location_samples']],device='cuda',dtype=torch.float64)
    dist.all_reduce(values)
    n,count,heat,l2=values.tolist()
    return dict(samples=int(n),location_samples=int(count),heat_bce=heat/count,mean_l2=l2/count,selection_loss=heat/count)


def rng():
    return dict(cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),numpy=np.random.get_state(),python=random.getstate())


def restore_rng(r):
    torch.set_rng_state(r['cpu']);torch.cuda.set_rng_state(r['cuda']);np.random.set_state(r['numpy']);random.setstate(r['python'])


def train_gf(key,rank,world,epochs):
    assert key in ['T01','T02'] and 2<=epochs<=15
    d=BASE/key/'gf';d.mkdir(parents=True,exist_ok=True)
    check=json.loads((BASE/'gradient_preflight.json').read_text())
    assert check['status']=='passed' and check['source_sha256']==digest(__file__)
    original_dir=probe.OUT/key
    first=torch.load(original_dir/'last.pt',map_location='cpu',weights_only=False)
    assert first['complete'] and first['epoch']==1 and len(first['history'])==1
    assert json.loads((original_dir/'status.json').read_text())['status']=='probe_complete'
    model,transform,gat=probe.build(probe.SPECS[key]);old.load_decoder(model,first['state_dict'])
    td=probe.TrainSource(transform,gat.transform,probe.SPECS[key]);vd=probe.validation_dataset(transform,gat.transform)
    assert len(td)==first['config']['train_samples'] and [e[0] for e in vd.entries]==first['config']['validation_ids']
    configuration=dict(variant=key,phase='gf',world_size=world,effective_batch=60,microbatch=4,epochs=15,
        initial_epoch1_checkpoint_sha256=digest(original_dir/'last.pt'),initial_source_config_sha256=digest(original_dir/'config.json'),
        source_sha256=digest(__file__),probe_source_sha256=digest(probe.__file__),base_teacher_source_sha256=digest(old.__file__),
        validation='same fixed source-only GF holdout as the probe, selected by minimum heatmap BCE; no source test or MVGT labels',
        scheduler='same 15-epoch cosine from1e-3 to1e-7, continue optimizer after epoch1',
        distributed='sum per-sample pixelmean heat BCE, multiply local loss by world/global_batch_count before DDP mean',
        randomness='New per-rank RNG stream at single-to-DDP transition; subsequent exact same-world resumes save all rank RNGs',
        data_note='5% GF image hash holdout, disclosed because paper did not specify source validation split')
    if (d/'config.json').exists():assert json.loads((d/'config.json').read_text())==configuration
    elif rank==0:atomic(d/'config.json',configuration)
    dist.barrier()
    optimizer=torch.optim.Adam([p for p in model.parameters() if p.requires_grad],lr=1e-3)
    optimizer.load_state_dict(first['optimizer'])
    history=first['history'];best=history[0]['validation']['heat_bce'];start_epoch=2;start_group=0;local_sums=None
    torch.manual_seed(420000+rank);np.random.seed(420000+rank);random.seed(420000+rank)
    if (d/'last.pt').exists():
        ck=torch.load(d/'last.pt',map_location='cpu',weights_only=False)
        assert ck['config']==configuration
        old.load_decoder(model,ck['state_dict']);optimizer.load_state_dict(ck['optimizer'])
        history=ck['history'];best=ck['best'];start_epoch=ck['epoch']+int(ck['complete'])
        start_group=0 if ck['complete'] else ck['next_group']
        local_sums=None if ck['complete'] else ck['rank_states'][rank]['sums']
        restore_rng(ck['rank_states'][rank]['rng']);del ck
    elif rank==0:
        old.save(d/'best_loss.pt',dict(state_dict=first['state_dict'],epoch=1,validation=history[0]['validation'],config=configuration))
    del first
    wrapped=DDP(FeatureDecoder(model),device_ids=[torch.cuda.current_device()],broadcast_buffers=False)
    dist.barrier()
    for epoch in range(start_epoch,epochs+1):
        td.base.epoch=epoch
        lr=1e-7+.5*(.001-1e-7)*(1+math.cos(math.pi*(epoch-1)/15))
        for g in optimizer.param_groups:g['lr']=lr
        order=np.random.default_rng(42+epoch).permutation(len(td))
        global_batches=[order[i:i+60].tolist() for i in range(0,len(order),60)]
        local_batches=[a[rank::world] or [a[0]] for a in global_batches[start_group:]]
        loader=torch.utils.data.DataLoader(td,batch_sampler=local_batches,num_workers=2,pin_memory=True,
            generator=torch.Generator().manual_seed(42+epoch+rank))
        wrapped.train();model.backbone.eval();gat.model.eval()
        sums=local_sums or dict(heat=0.,inside=0,samples=0,seconds=0.)
        started=time.time()

        def checkpoint(group,complete=False):
            state=dict(rng=rng(),sums=dict(sums,seconds=sums['seconds']+time.time()-started))
            gathered=[None]*world if rank==0 else None
            dist.gather_object(state,gathered,dst=0)
            if rank==0:
                old.save(d/'last.pt',dict(config=configuration,state_dict=old.decoder_state(model),optimizer=optimizer.state_dict(),
                    rank_states=gathered,epoch=epoch,next_group=group,complete=complete,history=history,best=best))
            dist.barrier()

        for index,b in enumerate(loader,start=start_group):
            images,boxes,crops,heat,inside=b
            global_n=len(global_batches[index]);local_n=len(global_batches[index][rank::world])
            effective_n=max(1,local_n);optimizer.zero_grad(set_to_none=True)
            hsum=0.
            for offset in range(0,effective_n,4):
                sl=slice(offset,offset+4)
                sync=wrapped.no_sync() if offset+4<effective_n else contextlib.nullcontext()
                with torch.no_grad():
                    feature=model.backbone(images[sl].cuda(non_blocking=True))
                    direction=F.normalize(gat.model(crops[sl].cuda(non_blocking=True))['gaze'][:,0],dim=-1)
                with sync:
                    prediction,_=wrapped(feature,boxes[sl].tolist(),direction)
                    target=heat[sl].cuda()
                    if model.spec['heatmap_size']!=64:
                        target=F.interpolate(target[:,None],(448,448),mode='bilinear',align_corners=False).squeeze(1)
                    unscaled=F.binary_cross_entropy(prediction,target,reduction='none').mean((-2,-1)).sum()
                    unscaled=unscaled if local_n else unscaled*0
                    value=unscaled*world/global_n
                    assert torch.isfinite(value)
                    value.backward();hsum+=float(unscaled.detach())
            finite=torch.stack([p.grad.norm() for p in model.parameters() if p.grad is not None])
            assert torch.isfinite(finite).all()
            optimizer.step();sums['heat']+=hsum;sums['inside']+=local_n;sums['samples']+=local_n
            if (index+1)%20==0 or index==start_group:
                total=torch.tensor([sums['heat'],sums['samples']],dtype=torch.float64,device='cuda');dist.all_reduce(total)
                if rank==0:
                    record=dict(variant=key,phase='gf',epoch=epoch,group=index+1,groups=len(global_batches),world_size=world,
                        global_batch=60,heat_bce=float(total[0]/total[1]),lr=lr,seconds=sums['seconds']+time.time()-started)
                    atomic(d/'progress.json',record);print('DDP_GF',json.dumps(record),flush=True)
            if (index+1)%100==0:checkpoint(index+1)
        validation=distributed_validation(model,gat,vd,rank,world)
        total=torch.tensor([sums['heat'],sums['samples']],dtype=torch.float64,device='cuda');dist.all_reduce(total)
        record=dict(epoch=epoch,validation=validation,train_heat_bce=float(total[0]/total[1]),
            seconds=sums['seconds']+time.time()-started,world_size=world)
        history.append(record)
        if validation['heat_bce']<best:
            best=validation['heat_bce']
            if rank==0:old.save(d/'best_loss.pt',dict(config=configuration,epoch=epoch,state_dict=old.decoder_state(model),validation=validation))
        if rank==0:
            old.save(d/f'epoch{epoch:02d}.pt',dict(config=configuration,epoch=epoch,state_dict=old.decoder_state(model),validation=validation))
            atomic(d/'history.json',history)
            print('DDP_GF_EPOCH_COMPLETE',key,json.dumps(record),flush=True)
        checkpoint(len(global_batches),True)
        start_group=0;local_sums=None
    if rank==0:
        complete=dict(status='gf_complete' if epochs==15 else 'partial',epoch=epochs,
            selected_epoch=min(history,key=lambda r:r['validation']['heat_bce'])['epoch'],
            best_loss_checkpoint_sha256=digest(d/'best_loss.pt'),config_sha256=digest(d/'config.json'),
            mixed_phase_complete=False)
        atomic(d/'status.json',complete)
    dist.barrier()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['smoke','gf'])
    p.add_argument('--variant',choices=['T01','T02']);p.add_argument('--epochs',type=int,default=15)
    args=p.parse_args();rank,local,world=setup()
    try:
        if args.stage=='smoke':gradient_smoke(rank,world)
        else:
            assert args.variant;train_gf(args.variant,rank,world,args.epochs)
    finally:dist.destroy_process_group()
