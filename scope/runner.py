"""Train and evaluate the SCOPE scorer on prepared frames in centimeters."""
import argparse
import json
from pathlib import Path
import yaml
import torch
import numpy as np
from torch.utils.data import DataLoader
from torch.nn import functional as F

from .model import SCOPE
from .supervision import make_loss
from .weights import fetch, load_model


def batch(paths):
    frames, labels = [], []
    for path in paths:
        with np.load(path, allow_pickle=False) as z:
            x = {k: torch.as_tensor(z[k]) for k in z.files}
        lab = json.loads(path.with_suffix('.json').read_text())
        v = len(x['RT'])
        labels.append(dict(target_xyz=lab['target_xyz'], target_valid=lab.get('target_valid', True),
                           common_localization=lab.get('common_localization', True),
                           inout=lab.get('inout', [0] * v), inout_valid=lab.get('inout_valid', [False] * v)))
        frames.append(x)
    n = max(len(x['query_mask']) for x in frames)
    for x in frames:
        pad = n - len(x['query_mask'])
        x['query_mask'] = F.pad(x['query_mask'].bool(), (0, pad))
        x['query_xyz_m'] = F.pad(x['query_xyz_m'], (0, 0, 0, pad))
    return ({k: torch.stack([x[k] for x in frames]) for k in frames[0]},
            {k: torch.tensor([y[k] for y in labels]) for k in labels[0]})


def files(root):
    paths = sorted(root.glob('*.npz'))
    if not paths:
        raise ValueError(f'No prepared frames found in {root}')
    return paths


def epoch(model, paths, args, optimizer=None):
    training = optimizer is not None
    model.train(training)
    bce = float(args.dataset != 'gfie')
    objective = make_loss(bce)
    total = np.zeros(5)
    distances, angles = [], []
    for x, y in DataLoader(paths, batch_size=args.batch_size, shuffle=False, collate_fn=batch):
        x, y = [{k: v.to(args.device) for k, v in group.items()} for group in (x, y)]
        y['target_xyz'] = y['target_xyz'].float()
        with torch.set_grad_enabled(training):
            pred = model(x)
            loss, info = objective(pred, y, x, 10.)
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite objective')
            if training and info['supervised_samples']:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'), error_if_nonfinite=True)
                optimizer.step()
        n, v = info['spatial_samples'], info['inout_views']
        total += [n, v, n * info['kl'].item(), n * info['direction'].item(), v * info['inout_bce'].item()]
        point = pred['gaze_xyz_m'].detach()
        if not torch.isfinite(point).all():
            raise ValueError('Nonfinite prediction')
        good = y['target_valid'].bool()
        distances.extend((point - y['target_xyz']).norm(dim=-1)[good].tolist())
        a, b = point - x['eye_xyz'], y['target_xyz'] - x['eye_xyz']
        mask = good & (a.norm(dim=-1) > 0) & (b.norm(dim=-1) > 0)
        angle = torch.atan2(torch.linalg.cross(a, b).norm(dim=-1), (a*b).sum(-1))
        angles.extend(torch.rad2deg(angle[mask]).tolist())
    n, v, kl, direction, binary = total
    if not n and not (v and bce):
        raise ValueError('No supervised samples')
    return dict(frames=len(paths), valid_3d=len(distances), valid_angles=len(angles), inout_views=int(v),
                distance_cm=float(np.mean(distances)) if distances else None,
                angle_deg=float(np.mean(angles)) if angles else None,
                loss=10 * (kl + direction) / max(n, 1) + bce * binary / max(v, 1))


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=['mvgt', 'gfie', 'egobody'])
    p.add_argument('--config', type=Path)
    p.add_argument('--fold')
    p.add_argument('--batch-size', type=int)
    p.add_argument('--device', default='cpu')
    return p


def parse_run(p):
    a = p.parse_args()
    cfg = yaml.safe_load(a.config.read_text()) if a.config else {}
    name = cfg.get('dataset', a.dataset)
    dataset = 'mvgt' if name == 'egobody-to-mvgt' else name
    if not dataset or a.dataset not in (None, dataset):
        p.error('Specify --dataset or a matching --config')
    if cfg:
        if len(cfg['folds']) == 1 and not a.fold:
            a.fold = next(iter(cfg['folds']))
        if a.fold not in cfg['folds'] or a.seed not in cfg['seeds']:
            p.error('Select a fold and seed from the configuration')
        if (cfg['optimizer'], cfg['selection'], cfg['decoder'], cfg['candidates']) != ('Adam', 'best_loss', 'global_mean', 400):
            p.error('Unsupported optimizer, selection, decoder or candidate budget')
    a.dataset = dataset
    a.batch_size = a.batch_size or cfg.get('batch_size', 8)
    a.lr = cfg.get('lr', 1e-4)
    a.patience = cfg.get('patience', 10)
    a.transfer = name == 'egobody-to-mvgt'
    if hasattr(a, 'epochs') and a.epochs is None:
        a.epochs = cfg.get('epochs', 100 if dataset == 'mvgt' else 60)
    return a


def train():
    p = parser()
    p.add_argument('--train', required=True, type=Path)
    p.add_argument('--val', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--seed', default=42, type=int)
    p.add_argument('--epochs', type=int)
    p.add_argument('--weights', default='checkpoints')
    a = parse_run(p)
    if a.train.resolve() == a.val.resolve() or a.epochs < 1:
        p.error('Use separate training and validation splits and positive epochs')
    training, validation = files(a.train), files(a.val)
    torch.manual_seed(a.seed)
    if a.transfer:
        model = load_model(fetch(f'egobody-wearer10-{a.seed}', a.weights), a.device)
    else:
        model = SCOPE().to(a.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=a.lr)
    best = best_distance = float('inf')
    last_improvement = 0
    a.output.mkdir(parents=True, exist_ok=False)
    with (a.output / 'history.jsonl').open('w') as log:
        for step in range(1, a.epochs + 1):
            order = np.random.default_rng(a.seed + step).permutation(len(training))
            tr = epoch(model, [training[i] for i in order], a, optimizer)
            val = epoch(model, validation, a)
            row = json.dumps(dict(epoch=step, train=tr, val=val), allow_nan=False)
            print(row, flush=True)
            print(row, file=log, flush=True)
            if val['distance_cm'] is not None and val['distance_cm'] < best_distance:
                best_distance = val['distance_cm']
                last_improvement = step
            if val['loss'] < best:
                best, last_improvement = val['loss'], step
                torch.save(dict(state_dict=model.state_dict(), epoch=step, seed=a.seed), a.output / 'best_loss.pt')
            if step - last_improvement >= a.patience:
                break


def evaluate():
    p = parser()
    p.add_argument('--frames', required=True, type=Path)
    p.add_argument('--checkpoint', required=True, type=Path)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--paper', action='store_true')
    a = parse_run(p)
    model = load_model(a.checkpoint, a.device)
    paths = files(a.frames)
    if a.paper:
        from .paper import score
        result = score(model, paths, a)
    else:
        result = epoch(model, paths, a)
    print(json.dumps(result, allow_nan=False))
