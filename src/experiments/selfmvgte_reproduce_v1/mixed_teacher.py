"""Source-only GF+VAT continuation; paper and upstream in/out LR alternatives.

This is separate from the frozen P teacher and the GF continuation. It is not
commissioned automatically: a completed GF teacher and a passed mixed preflight
are required. No source test set or MVGT annotation is used here.
"""
import argparse
import contextlib
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from experiments.selfmvgte_paper_v2.common import ROOT, atomic, digest
from experiments.selfmvgte_paper_v2 import teacher as old
from . import source_probe as probe
from . import distributed_teacher as parallel
from .diagnose_teacher import SourceDataset as EvalSource

BASE = parallel.BASE / 'mixed'
LR_OPTIONS = {'paper_uniform': 1e-5, 'upstream_inout': 1e-2}


def heldout(name, relative):
    if name == 'gf':
        return probe.heldout(relative)
    # All clips from the same source video remain together, including nearby
    # frames stored in different clip directories.
    video = Path(relative).parts[1]
    return int(hashlib.sha256(('selfmvgte-vat-video-val-v1:' + video).encode()).hexdigest()[:8], 16) % 20 == 0


class MixedSource(torch.utils.data.Dataset):
    def __init__(self, transform, gat_transform):
        self.base = old.SourceDataset('mixed', transform, gat_transform)
        self.indices = []
        self.excluded = []
        self.counts = {'gf': 0, 'vat': 0}
        self.paths = set()
        for i, (path, head, name) in enumerate(self.base.entries):
            box = np.asarray(head['bbox'])
            if not np.isfinite(box).all() or box[2] <= box[0] or box[3] <= box[1]:
                self.excluded.append(i)
                continue
            rel = str(Path(path).relative_to(ROOT / 'data/selfmvgte_teacher' / name))
            if heldout(name, rel):
                continue
            self.indices.append(i)
            self.paths.add((name, rel))
            self.counts[name] += 1
        assert min(self.counts.values()) > 0

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        return self.base[self.indices[index]]


def validation_sets(transform, gat_transform):
    result = {'gf': probe.validation_dataset(transform, gat_transform)}
    vat = EvalSource('vat', 'train', transform, gat_transform, 10**9)
    vat.entries = [e for e in vat.entries if heldout('vat', e[1])][:1024]
    assert len(vat) == 1024
    result['vat'] = vat
    return result


def build(variant):
    spec = dict(probe.SPECS[variant], joint_inout=True, gf_inframe_only=False)
    return probe.build(spec)


def validate(model, gat, datasets, rank):
    # Selection is source-domain macro loss: a large source cannot conceal
    # degradation on the other. Only rank zero evaluates the fixed 2x1024 set.
    result = None
    if rank == 0:
        scores = {key: probe.validate(model, gat, ds) for key, ds in datasets.items()}
        result = dict(sources=scores, selection_loss=float(np.mean([v['selection_loss'] for v in scores.values()])))
    objects = [result]
    dist.broadcast_object_list(objects, src=0)
    return objects[0]


def source_hashes():
    hashes = {Path(p).name: digest(p) for p in [__file__, parallel.__file__, probe.__file__, old.__file__]}
    for name in ['gf', 'vat']:
        hashes[name + '_train_manifest'] = digest(ROOT / 'data/selfmvgte_teacher' / name / 'train_preprocessed.json')
    for name in ['model.py', 'utils.py']:
        hashes['vendor_' + name] = digest(ROOT / 'src/vendor/gazelle/gazelle' / name)
    return hashes


def smoke(rank, world):
    # Reuse the independently derived serial/DDP gradient check, including
    # unequal localization masks and in/out denominators.
    check = json.loads((parallel.BASE / 'gradient_preflight.json').read_text())
    assert check['status'] == 'passed' and check['source_sha256'] == digest(parallel.__file__)
    model, transform, gat = build('T02')
    td = MixedSource(transform, gat.transform)
    vd = validation_sets(transform, gat.transform)
    for key, dataset in vd.items():
        assert not td.paths & {(key, e[1]) for e in dataset.entries}
    train_videos = {Path(p).parts[1] for name, p in td.paths if name == 'vat'}
    assert not train_videos & {Path(e[1]).parts[1] for e in vd['vat'].entries}
    # Each rank sees both datasets and mixed in/out labels where available.
    wanted = [(name, inside) for name in ['gf', 'vat'] for inside in [0, 1]]
    ids = []
    for name, inside in wanted:
        matches = [i for i, j in enumerate(td.indices)
                   if td.base.entries[j][2] == name and td.base.entries[j][1]['inout'] == inside]
        assert len(matches) > rank
        ids.append(matches[rank])
    images, boxes, crops, heat, inside = next(iter(torch.utils.data.DataLoader(td, batch_sampler=[ids], num_workers=0)))
    wrapped = DDP(parallel.FeatureDecoder(model), device_ids=[torch.cuda.current_device()], broadcast_buffers=False)
    wrapped.train(); model.backbone.eval(); gat.model.eval()
    with torch.no_grad():
        features = model.backbone(images.cuda())
        direction = F.normalize(gat.model(crops.cuda())['gaze'][:, 0], dim=-1)
    prediction, probability = wrapped(features, boxes.tolist(), direction)
    target = F.interpolate(heat[:, None].cuda(), (448, 448), mode='bilinear', align_corners=False).squeeze(1)
    label = inside.cuda()
    value = (F.binary_cross_entropy(prediction, target, reduction='none').mean((-2, -1)) * label).sum() / label.sum()
    value = value + F.binary_cross_entropy(probability, label)
    value.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    assert all(p.grad is None for p in model.backbone.parameters())
    assert model.direction_mlp[0].weight.grad.abs().sum() > 0
    assert model.inout_token.weight.grad.abs().sum() > 0
    assert sum(p.grad.abs().sum() for p in model.inout_head.parameters()) > 0
    checksum = sum(p.grad.sum() for p in model.parameters() if p.grad is not None).reshape(1)
    gathered = [torch.zeros_like(checksum) for _ in range(world)]
    dist.all_gather(gathered, checksum)
    assert all(torch.allclose(gathered[0], item, atol=1e-5) for item in gathered)
    if rank == 0:
        result = dict(status='passed',sources=source_hashes(),world_size=world,train_counts=td.counts,
            validation_counts={k: len(v) for k, v in vd.items()},image_overlap=0,vat_video_overlap=0,
            excluded_invalid_indices=td.excluded,finite_gradients=True,inout_and_direction_gradients=True,
            frozen_backbone=True,ddp_gradient_preflight_sha256=digest(parallel.BASE / 'gradient_preflight.json'))
        atomic(BASE / 'preflight.json', result)
        print('MIXED_PREFLIGHT', json.dumps(result), flush=True)
    dist.barrier()


def train(variant, lr_mode, epochs, rank, world):
    assert 1 <= epochs <= 8
    preflight = json.loads((BASE / 'preflight.json').read_text())
    assert preflight['status'] == 'passed' and preflight['sources'] == source_hashes()
    gfdir = parallel.BASE / variant / 'gf'
    gf_status = json.loads((gfdir / 'status.json').read_text())
    assert gf_status['status'] == 'gf_complete' and gf_status['epoch'] == 15
    assert gf_status['best_loss_checkpoint_sha256'] == digest(gfdir / 'best_loss.pt')
    initial = torch.load(gfdir / 'best_loss.pt', map_location='cpu', weights_only=False)
    d = BASE / variant / lr_mode
    d.mkdir(parents=True, exist_ok=True)
    model, transform, gat = build(variant)
    old.load_decoder(model, initial['state_dict'])
    td = MixedSource(transform, gat.transform)
    vd = validation_sets(transform, gat.transform)
    configuration = dict(variant=variant,lr_mode=lr_mode,world_size=world,effective_batch=60,microbatch=4,epochs=8,
        gf_checkpoint_sha256=digest(gfdir / 'best_loss.pt'),gf_selected_epoch=initial['epoch'],sources=source_hashes(),
        train_counts=td.counts,validation_ids={k: [e[0] for e in v.entries] for k, v in vd.items()},
        lr_non_inout=1e-5,lr_inout=LR_OPTIONS[lr_mode],sampling='all valid GF and VAT train heads, no frame subsampling; source-only image/video holdouts',
        loss='mean pixel BCE over global in-frame samples plus in/out BCE over all global samples',
        selection='minimum equal-source mean of heat BCE + in/out BCE; earliest tie',
        disclosure='Self-MVGTE states LR1e-5; upstream Gaze-LLE uses LR1e-2 for new in/out params. These are separate source-only recipe alternatives.')
    if (d / 'config.json').exists():
        assert json.loads((d / 'config.json').read_text()) == configuration
    elif rank == 0:
        atomic(d / 'config.json', configuration)
    groups = [dict(params=[p for n, p in model.named_parameters() if p.requires_grad and ('inout' in n) == flag],
                   lr=LR_OPTIONS[lr_mode] if flag else 1e-5) for flag in [False, True]]
    optimizer = torch.optim.Adam(groups)
    history = []; best = float('inf'); first_epoch = 1; first_group = 0; prior_sums = None
    torch.manual_seed(430000 + rank); np.random.seed(430000 + rank); random.seed(430000 + rank)
    if (d / 'last.pt').exists():
        ck = torch.load(d / 'last.pt', map_location='cpu', weights_only=False)
        assert ck['config'] == configuration
        old.load_decoder(model, ck['state_dict']); optimizer.load_state_dict(ck['optimizer'])
        history = ck['history']; best = ck['best']; first_epoch = ck['epoch'] + int(ck['complete'])
        first_group = 0 if ck['complete'] else ck['next_group']
        prior_sums = None if ck['complete'] else ck['rank_states'][rank]['sums']
        parallel.restore_rng(ck['rank_states'][rank]['rng'])
        del ck
    del initial
    wrapped = DDP(parallel.FeatureDecoder(model), device_ids=[torch.cuda.current_device()], broadcast_buffers=False)
    if not history and first_group == 0:
        initial_validation = validate(model, gat, vd, rank)
        if rank == 0: atomic(d / 'initial_validation.json', initial_validation)
    for epoch in range(first_epoch, epochs + 1):
        td.base.epoch = epoch + 15
        order = np.random.default_rng(42 + epoch + 15).permutation(len(td))
        batches = [order[i:i + 60].tolist() for i in range(0, len(order), 60)]
        local_batches = [b[rank::world] or [b[0]] for b in batches[first_group:]]
        loader = torch.utils.data.DataLoader(td, batch_sampler=local_batches, num_workers=2, pin_memory=True,
            generator=torch.Generator().manual_seed(42 + epoch + 15 + rank))
        sums = prior_sums or dict(heat=0.,bce=0.,inside=0,samples=0,seconds=0.)
        wrapped.train(); model.backbone.eval(); gat.model.eval(); started = time.time()

        def checkpoint(next_group, complete=False):
            state = dict(rng=parallel.rng(),sums=dict(sums,seconds=sums['seconds'] + time.time() - started))
            gathered = [None] * world if rank == 0 else None
            dist.gather_object(state, gathered, dst=0)
            if rank == 0:
                old.save(d / 'last.pt',dict(config=configuration,state_dict=old.decoder_state(model),optimizer=optimizer.state_dict(),
                    rank_states=gathered,epoch=epoch,next_group=next_group,complete=complete,history=history,best=best))
            dist.barrier()

        for index, batch in enumerate(loader, start=first_group):
            images, boxes, crops, heat, inside = batch
            n = len(batches[index][rank::world]); global_n = len(batches[index])
            count = inside[:n].sum().cuda()
            dist.all_reduce(count)
            global_inside = max(1, int(count))
            optimizer.zero_grad(set_to_none=True); heat_sum = bce_sum = 0.
            for offset in range(0, max(1, n), 4):
                sl = slice(offset, offset + 4)
                with torch.no_grad():
                    features = model.backbone(images[sl].cuda(non_blocking=True))
                    direction = F.normalize(gat.model(crops[sl].cuda(non_blocking=True))['gaze'][:, 0], dim=-1)
                sync = wrapped.no_sync() if offset + 4 < max(1, n) else contextlib.nullcontext()
                with sync:
                    prediction, probability = wrapped(features, boxes[sl].tolist(), direction)
                    target = heat[sl].cuda(); label = inside[sl].cuda()
                    if model.spec['heatmap_size'] != 64:
                        target = F.interpolate(target[:, None],(448,448),mode='bilinear',align_corners=False).squeeze(1)
                    h = (F.binary_cross_entropy(prediction,target,reduction='none').mean((-2,-1)) * label).sum()
                    b = F.binary_cross_entropy(probability,label,reduction='sum')
                    if not n: h = h * 0; b = b * 0
                    value = world * (h / global_inside + b / global_n)
                    assert torch.isfinite(value)
                    value.backward(); heat_sum += float(h.detach()); bce_sum += float(b.detach())
            assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
            optimizer.step()
            sums['heat'] += heat_sum; sums['bce'] += bce_sum
            sums['inside'] += int(inside[:n].sum()); sums['samples'] += n
            if (index + 1) % 20 == 0 or index == first_group:
                totals = torch.tensor([sums[k] for k in ['heat','bce','inside','samples']],dtype=torch.float64,device='cuda')
                dist.all_reduce(totals)
                if rank == 0:
                    record = dict(epoch=epoch,group=index+1,groups=len(batches),heat_bce=float(totals[0]/totals[2].clamp_min(1)),
                        inout_bce=float(totals[1]/totals[3]),seconds=sums['seconds']+time.time()-started,world_size=world)
                    atomic(d / 'progress.json',record); print('MIXED_TRAIN',json.dumps(record),flush=True)
            if (index + 1) % 100 == 0: checkpoint(index + 1)
        validation = validate(model, gat, vd, rank)
        totals = torch.tensor([sums[k] for k in ['heat','bce','inside','samples']],dtype=torch.float64,device='cuda')
        dist.all_reduce(totals)
        record = dict(epoch=epoch,validation=validation,train_heat_bce=float(totals[0]/totals[2].clamp_min(1)),
            train_inout_bce=float(totals[1]/totals[3]),seconds=sums['seconds']+time.time()-started)
        history.append(record)
        if validation['selection_loss'] < best:
            best = validation['selection_loss']
            if rank == 0:
                old.save(d / 'best_loss.pt',dict(config=configuration,epoch=epoch,validation=validation,state_dict=old.decoder_state(model)))
        if rank == 0:
            old.save(d / f'epoch{epoch:02d}.pt',dict(config=configuration,epoch=epoch,validation=validation,state_dict=old.decoder_state(model)))
            atomic(d / 'history.json',history); print('MIXED_EPOCH_COMPLETE',json.dumps(record),flush=True)
        checkpoint(len(batches),True); first_group=0; prior_sums=None
    if rank == 0:
        atomic(d / 'status.json',dict(status='mixed_complete' if epochs==8 else 'partial',epochs=epochs,
            selected_epoch=min(history,key=lambda r:r['validation']['selection_loss'])['epoch'],
            checkpoint_sha256=digest(d / 'best_loss.pt'),config_sha256=digest(d / 'config.json')))
    dist.barrier()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',choices=['smoke','train'])
    parser.add_argument('--variant',choices=['T01','T02'],default='T02')
    parser.add_argument('--lr-mode',choices=LR_OPTIONS,default='paper_uniform')
    parser.add_argument('--epochs',type=int,default=8)
    args = parser.parse_args()
    rank, local, world = parallel.setup()
    try:
        if args.stage == 'smoke': smoke(rank,world)
        else: train(args.variant,args.lr_mode,args.epochs,rank,world)
    finally:
        dist.destroy_process_group()
