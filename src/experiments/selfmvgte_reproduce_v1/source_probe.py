"""One-epoch source-only checks before commissioning a replacement teacher.

T00 checks the native Gaze-LLE recipe. T01 adds only the direction token.
T02 changes the heatmap loss resolution to the paper's stated 448 output.
T03 checks the prior joint in/out GF recipe (also includes out-of-frame heads).
Source test and all MVGT labels are inaccessible to this training entry point.
"""
import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.selfmvgte_paper_v2.common import ROOT, atomic, digest
from experiments.selfmvgte_paper_v2 import teacher as old
from cvgte.adapters import OriginalGazelle, GaTDirection
from .diagnose_teacher import SourceDataset as EvalSource, collate as eval_collate

OUT = ROOT / 'outputs/selfmvgte_reproduce_v1/source_probes'
SPECS = {
    'T00': dict(direction_token=False, heatmap_size=64, joint_inout=False, gf_inframe_only=True),
    'T01': dict(direction_token=True, heatmap_size=64, joint_inout=False, gf_inframe_only=True),
    'T02': dict(direction_token=True, heatmap_size=448, joint_inout=False, gf_inframe_only=True),
    'T03': dict(direction_token=True, heatmap_size=448, joint_inout=True, gf_inframe_only=False),
}


def heldout(path):
    # Split by image: multiple annotated heads of the same image stay together.
    return int(hashlib.sha256(('selfmvgte-source-val-v1:' + path).encode()).hexdigest()[:8], 16) % 20 == 0


class ProbeModel(old.TokenTeacher):
    def __init__(self, backbone, spec):
        super().__init__(backbone)
        self.spec = spec
        if not spec['joint_inout']:
            self.inout_token.requires_grad_(False)
            self.inout_head.requires_grad_(False)
        if not spec['direction_token']:
            self.direction_mlp.requires_grad_(False)

    def from_features(self, feature, boxes, direction):
        x = self.linear(feature) + self.pos_embed
        masks = torch.cat(self.get_input_head_maps([[b] for b in boxes]), 0).to(x.device)
        x = (x + masks[:, None] * self.head_token.weight[..., None, None]).flatten(2).transpose(1, 2)
        tokens = []
        if self.spec['joint_inout']:
            tokens.append(self.inout_token.weight[None].expand(len(x), -1, -1))
        if self.spec['direction_token']:
            tokens.append(self.direction_mlp(direction.float())[:, None])
        offset = len(tokens)
        tokens.append(x)
        x = self.transformer(torch.cat(tokens, 1))
        probability = self.inout_head(x[:, 0]).squeeze(-1) if self.spec['joint_inout'] else None
        scene = x[:, offset:].transpose(1, 2).reshape(len(x), 256, 32, 32)
        heat = self.heatmap_head(scene).squeeze(1)
        if self.spec['heatmap_size'] != 64:
            heat = F.interpolate(heat[:, None], (448,448), mode='bilinear', align_corners=False).squeeze(1)
        return heat, probability


class TrainSource(torch.utils.data.Dataset):
    def __init__(self, transform, gat_transform, spec):
        self.base = old.SourceDataset('gf', transform, gat_transform)
        self.indices = []
        self.excluded = []
        root = ROOT / 'data/selfmvgte_teacher/gf'
        for i, (path, head, _) in enumerate(self.base.entries):
            b = np.asarray(head['bbox'])
            if not np.isfinite(b).all() or b[2] <= b[0] or b[3] <= b[1]:
                self.excluded.append(i)
                continue
            if heldout(str(Path(path).relative_to(root))):
                continue
            if spec['gf_inframe_only'] and head['inout'] != 1:
                continue
            self.indices.append(i)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        # Original source indices retain matching augmentation across recipes.
        return self.base[self.indices[i]]


def validation_dataset(transform, gat_transform):
    ds = EvalSource('gf', 'train', transform, gat_transform, 10**9)
    ds.entries = [e for e in ds.entries if heldout(e[1])][:1024]
    assert len(ds.entries) == 1024
    return ds


def build(spec):
    original = OriginalGazelle(ROOT)
    # Draw common random decoder weights after loading the frozen asset, so the
    # four recipes have identical linear/transformer/heat-head initialization.
    torch.manual_seed(42)
    model = ProbeModel(original.model.backbone, spec).cuda()
    transform = original.transform
    del original
    gat = GaTDirection(ROOT)
    return model, transform, gat


@torch.no_grad()
def validate(model, gat, dataset):
    model.eval()
    errors = []
    heat_sum = bce_sum = 0.
    count = views = 0
    probabilities = []
    labels = []
    for b in torch.utils.data.DataLoader(dataset, batch_size=4, num_workers=4, collate_fn=eval_collate):
        feature = model.backbone(b['images'].cuda())
        direction = F.normalize(gat.model(b['crops'].cuda())['gaze'][:,0], dim=-1) if model.spec['direction_token'] else None
        heat, probability = model.from_features(feature, b['boxes'], direction)
        size = heat.shape[-1]
        peak = heat.flatten(1).argmax(-1).cpu().numpy()
        uv = np.c_[(peak % size + .5)/size, (peak // size + .5)/size]
        targets = []
        inside = []
        for i, a in enumerate(b['annotations']):
            label = int(a['inside'])
            inside.append(label)
            target = a['uv'][0]
            targets.append(old.utils.get_heatmap(*target, 64, 64) if label else torch.zeros(64,64))
            if label:
                errors.append(float(np.linalg.norm(uv[i] - target)))
        target = torch.stack(targets).cuda()
        if size != 64:
            target = F.interpolate(target[:,None], (size,size), mode='bilinear', align_corners=False).squeeze(1)
        mask = torch.as_tensor(inside, device='cuda', dtype=torch.bool)
        if mask.any():
            heat_sum += float(F.binary_cross_entropy(heat[mask], target[mask], reduction='none').mean((-2,-1)).sum())
            count += int(mask.sum())
        if probability is not None:
            bce_sum += float(F.binary_cross_entropy(probability, mask.float(), reduction='sum'))
            probabilities.extend(probability.cpu().tolist())
            labels.extend(inside)
        views += len(inside)
    result = dict(samples=views, location_samples=count, mean_l2=float(np.mean(errors)), heat_bce=heat_sum/count,
        inout_bce=bce_sum/views if model.spec['joint_inout'] else None)
    result['selection_loss'] = result['heat_bce'] + (result['inout_bce'] or 0.)
    if probabilities:
        from cvgte.evaluation import average_precision
        result['inout_ap'] = average_precision(labels, probabilities)
    return result


def state_hash(model):
    h = hashlib.sha256()
    for name, value in old.decoder_state(model).items():
        h.update(name.encode())
        h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def smoke(key):
    spec = SPECS[key]
    model, transform, gat = build(spec)
    ds = TrainSource(transform, gat.transform, spec)
    vd = validation_dataset(transform, gat.transform)
    train_paths = {ds.base.entries[i][0] for i in ds.indices}
    assert not train_paths & {str(vd.root / e[1]) for e in vd.entries}
    images, boxes, crops, heat, inside = next(iter(torch.utils.data.DataLoader(ds, batch_size=4, shuffle=False)))
    model.train()
    model.backbone.eval()
    with torch.no_grad():
        feature = model.backbone(images.cuda())
        direction = F.normalize(gat.model(crops.cuda())['gaze'][:,0], dim=-1)
    if key == 'T00':
        # Functional equality to the vendor Gaze-LLE GF forward, before updates.
        from gazelle.model import GazeLLE
        native = GazeLLE(model.backbone, inout=False).cuda()
        native.load_gazelle_state_dict({k:v for k,v in old.decoder_state(model).items() if not k.startswith(('inout_', 'direction_mlp.'))})
        native.eval(); model.eval()
        with torch.no_grad():
            reference = torch.cat(native({'images':images.cuda(), 'bboxes':[[b] for b in boxes.tolist()]})['heatmap'])
            got, _ = model.from_features(feature, boxes.tolist(), direction)
            assert torch.allclose(reference, got, atol=1e-6), float((reference-got).abs().max())
        del native
        model.train();model.backbone.eval()
    pred, prob = model.from_features(feature, boxes.tolist(), direction)
    target = heat.cuda()
    if spec['heatmap_size'] != 64:
        target = F.interpolate(target[:,None], (448,448), mode='bilinear', align_corners=False).squeeze(1)
    mask = inside.cuda().bool()
    value = F.binary_cross_entropy(pred[mask], target[mask])
    if prob is not None:
        value = value + F.binary_cross_entropy(prob, inside.cuda())
    value.backward()
    assert torch.isfinite(value) and all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    assert all(p.grad is None for p in model.backbone.parameters())
    if spec['direction_token']:
        assert model.direction_mlp[0].weight.grad.abs().sum() > 0
    if not spec['joint_inout']:
        assert all(p.grad is None for p in model.inout_head.parameters())
    result = dict(status='passed', variant=key, spec=spec, train_samples=len(ds), source_validation_samples=len(vd),
        image_overlap=0, excluded_invalid_indices=ds.excluded, script_sha256=digest(__file__))
    atomic(OUT / key / 'preflight.json', result)
    print('PROBE_PREFLIGHT', json.dumps(result), flush=True)


def train(key, epochs):
    spec = SPECS[key]
    d = OUT / key
    preflight = json.loads((d / 'preflight.json').read_text())
    assert preflight['status'] == 'passed' and preflight['script_sha256'] == digest(__file__)
    model, transform, gat = build(spec)
    ds = TrainSource(transform, gat.transform, spec)
    vd = validation_dataset(transform, gat.transform)
    config = dict(variant=key, spec=spec, seed=42, effective_batch=60, microbatch=4, initial_lr=.001,
        lr_schedule='15-epoch cosine, eta_min=1e-7', current_scope='one epoch diagnostic; not a finished teacher',
        train_samples=len(ds), validation_ids=[e[0] for e in vd.entries], image_split='sha256 path modulo20: zero held out',
        source_manifest_sha256=digest(ROOT / 'data/selfmvgte_teacher/gf/train_preprocessed.json'),
        script_sha256=digest(__file__), inherited_augmentation_sha256=digest(old.__file__), initial_decoder_sha256=state_hash(model),
        data_note='T03 has out-of-frame GF heads plus in/out loss. It is a recipe comparison, not a pure token ablation.')
    if (d / 'config.json').exists():
        assert json.loads((d / 'config.json').read_text()) == config
    atomic(d / 'config.json', config)
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=.001)
    history = []
    first_epoch = 1
    start_group = 0
    saved = None
    if (d / 'last.pt').exists():
        saved = torch.load(d / 'last.pt', map_location='cpu', weights_only=False)
        assert saved['config'] == config
        old.load_decoder(model, saved['state_dict'])
        optimizer.load_state_dict(saved['optimizer'])
        old.restore_rng(saved['rng'])
        history = saved['history']
        first_epoch = saved['epoch'] + int(saved['complete'])
        start_group = 0 if saved['complete'] else saved['next_group']
    else:
        atomic(d / 'initial_validation.json', validate(model, gat, vd))
    for epoch in range(first_epoch, epochs+1):
        ds.base.epoch = epoch
        lr = 1e-7 + .5*(.001-1e-7)*(1+math.cos(math.pi*(epoch-1)/15))
        for g in optimizer.param_groups:
            g['lr'] = lr
        order = np.random.default_rng(42+epoch).permutation(len(ds))
        batch_indices = [order[i:i+60].tolist() for i in range(start_group*60, len(ds), 60)]
        loader = torch.utils.data.DataLoader(ds, batch_sampler=batch_indices, num_workers=4, pin_memory=True,
            generator=torch.Generator().manual_seed(42+epoch))
        model.train();model.backbone.eval();gat.model.eval()
        sums = saved['sums'] if saved and not saved['complete'] else dict(heat=0., bce=0., samples=0, inside=0, seconds=0.)
        started = time.time()
        total_groups = math.ceil(len(ds)/60)

        def save(next_group, complete=False):
            old.save(d / 'last.pt', dict(config=config, state_dict=old.decoder_state(model), optimizer=optimizer.state_dict(),
                rng=old.rng_state(), epoch=epoch, next_group=next_group, complete=complete, history=history,
                sums=dict(sums, seconds=sums['seconds']+time.time()-started)))

        for group_index, batch in enumerate(loader, start=start_group):
            images, boxes, crops, target64, inside = batch
            n = len(inside)
            nin = max(1, int(inside.sum()))
            optimizer.zero_grad(set_to_none=True)
            heat_total = bce_total = 0.
            for offset in range(0, n, 4):
                sl = slice(offset, offset+4)
                with torch.no_grad():
                    feature = model.backbone(images[sl].cuda())
                    direction = F.normalize(gat.model(crops[sl].cuda())['gaze'][:,0], dim=-1) if spec['direction_token'] else None
                heat, probability = model.from_features(feature, boxes[sl].tolist(), direction)
                target = target64[sl].cuda()
                if spec['heatmap_size'] != 64:
                    target = F.interpolate(target[:,None], (448,448), mode='bilinear', align_corners=False).squeeze(1)
                label = inside[sl].cuda()
                h = (F.binary_cross_entropy(heat, target, reduction='none').mean((-2,-1))*label).sum()/nin
                b = F.binary_cross_entropy(probability, label, reduction='sum')/n if probability is not None else h*0
                value = h+b
                assert torch.isfinite(value)
                value.backward()
                heat_total += float(h.detach());bce_total += float(b.detach())
            assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
            optimizer.step()
            sums['heat'] += heat_total*int(inside.sum());sums['inside'] += int(inside.sum())
            sums['bce'] += bce_total*n;sums['samples'] += n
            if (group_index+1)%20 == 0 or group_index == start_group:
                progress = dict(variant=key, epoch=epoch, group=group_index+1, groups=total_groups, lr=lr,
                    train_heat_bce=sums['heat']/max(1,sums['inside']), train_inout_bce=sums['bce']/sums['samples'],
                    seconds=sums['seconds']+time.time()-started)
                atomic(d / 'progress.json', progress)
                print('PROBE_TRAIN', json.dumps(progress), flush=True)
            if (group_index+1)%100 == 0:
                save(group_index+1)
        metrics = validate(model, gat, vd)
        record = dict(epoch=epoch, validation=metrics, train_heat_bce=sums['heat']/max(1,sums['inside']),
            train_inout_bce=sums['bce']/sums['samples'], seconds=sums['seconds']+time.time()-started)
        history.append(record)
        old.save(d / f'epoch{epoch:02d}.pt', dict(config=config, epoch=epoch, state_dict=old.decoder_state(model), validation=metrics))
        save(total_groups, True)
        atomic(d / 'history.json', history)
        atomic(d / 'status.json', dict(status='probe_complete', completed_epochs=epoch, formal_teacher_ready=False))
        print('PROBE_COMPLETE', key, json.dumps(record), flush=True)
        start_group = 0;saved = None


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['smoke', 'train', 'run'])
    p.add_argument('--variant', choices=SPECS, required=True)
    p.add_argument('--epochs', type=int, default=1)
    args = p.parse_args()
    torch.set_num_threads(2)
    random.seed(42);np.random.seed(42);torch.manual_seed(42)
    (OUT / args.variant).mkdir(parents=True, exist_ok=True)
    if args.stage in ['smoke', 'run']:
        smoke(args.variant)
    if args.stage in ['train', 'run']:
        train(args.variant, args.epochs)
