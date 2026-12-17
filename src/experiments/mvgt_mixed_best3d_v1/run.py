"""Train the original 12 recipes, select by validation 3D, then evaluate test."""
import argparse
import csv
import fcntl
import hashlib
import json
import math
import random
import time

import numpy as np
import torch
from torch.nn import functional as F
from cvgte import factorial_train as ft, direction_swap_experiment as ds, w_series as w1
from cvgte.training import atomic_json, file_hash, read_jsonl, seed_everything
from cvgte.uniform_decode import decode_prediction
from cvgte.w8_gt2d_supervision import legacy_geometry
from cvgte.evaluation import metrics_for, average_precision
from . import inputs as inp


def run_dir(variant, seed):
    return inp.OUT/inp.FOLD/f'seed{seed}'/variant


def selection_step(best_3d, best_loss, bad, validation):
    d3, loss = validation['distance_3d_cm'], validation['loss']
    if not (math.isfinite(d3) and math.isfinite(loss)):
        raise ValueError('Nonfinite validation metric; checkpoint selection prohibited')
    improve_3d, improve_loss = d3 < best_3d, loss < best_loss
    return (min(best_3d, d3), min(best_loss, loss), 0 if improve_3d else bad+1,
            improve_3d, improve_loss)


def save_checkpoint(value, path):
    tmp = path.with_suffix(path.suffix+'.tmp')
    torch.save(value, tmp)
    tmp.replace(path)


def run_epoch(model, data, order, optimizer=None):
    model.train(optimizer is not None)
    totals = dict(kl_sum=0., bce_sum=0., spatial_samples=0, inout_views=0,
                  supervised_samples=0, samples=0, skipped_batches=0)
    distances3, distances2, truth, scores = [], [], [], []
    for start in range(0, len(order), 8):
        x, y, ids = data.batch(order[start:start+8], 'cuda')
        with torch.set_grad_enabled(optimizer is not None):
            prediction = model(x)
            value, detail = inp.loss(prediction, y, x, data.spec['supervision'])
            if not torch.isfinite(value):
                raise RuntimeError('Nonfinite training/validation loss')
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                if detail['supervised_samples']:
                    value.backward()
                    if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                        raise RuntimeError('Nonfinite gradient')
                    optimizer.step()
                else:
                    totals['skipped_batches'] += 1
        if optimizer is None:
            decoded = decode_prediction(prediction, x, 'global_mean', gamma=model.gate_gamma)
            m3 = y['target_valid'].bool()
            distances3.extend(torch.linalg.vector_norm(
                decoded['gaze_xyz_m'].double()-y['target_xyz'].double(), dim=-1)[m3].cpu().tolist())
            m2 = y['location_valid'].bool()
            distances2.extend(torch.linalg.vector_norm(
                decoded['reprojected_uv'].double()-y['uv'].double(), dim=-1)[m2].cpu().tolist())
            mi = y['inout_valid'].bool()
            truth.extend(y['inout'][mi].cpu().tolist())
            scores.extend(decoded['inout_probability'][mi].cpu().tolist())
        totals['kl_sum'] += float(detail['kl'])*detail['spatial_samples']
        totals['bce_sum'] += float(detail['inout_bce'])*detail['inout_views']
        for k in ['spatial_samples', 'inout_views', 'supervised_samples']:
            totals[k] += detail[k]
        totals['samples'] += len(ids)
    totals['kl'] = totals.pop('kl_sum')/max(1, totals['spatial_samples'])
    totals['inout_bce'] = totals.pop('bce_sum')/max(1, totals['inout_views'])
    totals['loss'] = 10*totals['kl']+totals['inout_bce']
    totals['input_samples'] = len(data.rows)
    totals['input_abstentions'] = len(data.rows)-len(order)
    if optimizer is None:
        assert distances3, 'No validation 3D targets'
        totals.update(distance_3d_cm=float(np.mean(distances3)),
                      distance_2d_normalized=float(np.mean(distances2)),
                      inout_ap=average_precision(truth, scores),
                      localization_metric_samples=len(distances3))
    return totals


def train(variant, seed):
    inp.verify()
    preflight = json.loads((inp.OUT/'preflight.json').read_text())
    assert preflight['status'] == 'passed'
    assert preflight['protocol_sha256'] == file_hash(inp.OUT/'protocol.json')
    d = run_dir(variant, seed)
    d.mkdir(parents=True, exist_ok=True)
    if (d/'run.json').exists() and json.loads((d/'run.json').read_text())['status'] == 'complete':
        return
    spec = inp.VARIANTS[variant]
    tr = [r for r in inp.rows() if r['split'] == 'train']
    va = [r for r in inp.rows() if r['split'] == 'val']
    td = inp.Dataset(tr, inp.FOLD, variant, inp.supervision_labels(inp.FOLD, tr))
    vd = inp.Dataset(va, inp.FOLD, variant, inp.supervision_labels(inp.FOLD, va))
    ti, vi = td.usable_indices(), vd.usable_indices()
    model, args, source = ft.build_model(spec['scorer'], seed)
    initial_hash = w1.state_hash(model)
    seed_everything(seed)
    model = model.cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    protocol_hash = file_hash(inp.OUT/'protocol.json')
    atomic_json(d/'config.json', dict(variant=variant, seed=seed, factors=spec, policy=inp.POLICY,
        model_arguments=args, init=source, initial_state_sha256=initial_hash, protocol_sha256=protocol_hash))
    first, best3d, bestloss, bad, history = 1, float('inf'), float('inf'), 0, []
    elapsed_before, started = 0., time.time()
    if (d/'last.pt').exists():
        ck = torch.load(d/'last.pt', map_location='cpu', weights_only=False)
        assert ck['protocol_sha256'] == protocol_hash and ck['initial_state_sha256'] == initial_hash
        assert ck['variant'] == variant and ck['seed'] == seed
        model.load_state_dict(ck['state_dict'])
        optimizer.load_state_dict(ck['optimizer'])
        first, best3d, bestloss, bad, history = ck['epoch']+1, ck['best_3d'], ck['best_loss'], ck['bad'], ck['history']
        elapsed_before = history[-1]['seconds']
        torch.set_rng_state(ck['rng_cpu'])
        torch.cuda.set_rng_state_all(ck['rng_cuda'])
        np.random.set_state(ck['rng_numpy'])
        random.setstate(ck['rng_python'])
        del ck
    if first == 1:
        with torch.no_grad():
            initial = run_epoch(model, vd, vi)
        atomic_json(d/'initial_validation.json', dict(epoch=0, val=initial))
        print('BEST3D_INITIAL', variant, seed, json.dumps(initial), flush=True)
    for epoch in range(first, 101):
        if bad >= 10:
            break
        full = np.random.default_rng(seed+epoch).permutation(len(tr))
        order = full[np.isin(full, ti)]
        torch.cuda.synchronize()
        t = time.perf_counter()
        training = run_epoch(model, td, order, optimizer)
        torch.cuda.synchronize()
        train_seconds = time.perf_counter()-t
        t = time.perf_counter()
        with torch.no_grad():
            validation = run_epoch(model, vd, vi)
        torch.cuda.synchronize()
        val_seconds = time.perf_counter()-t
        if history:
            assert validation['localization_metric_samples'] == history[0]['val']['localization_metric_samples']
        best3d, bestloss, bad, save3d, saveloss = selection_step(best3d, bestloss, bad, validation)
        history.append(dict(epoch=epoch, train=training, val=validation,
            train_seconds=train_seconds, val_seconds=val_seconds, seconds=elapsed_before+time.time()-started,
            improved_3d=save3d, improved_loss=saveloss, patience_used=bad,
            full_order_sha256=hashlib.sha256('\n'.join(tr[i]['sample_id'] for i in full).encode()).hexdigest()))
        info = dict(state_dict=model.state_dict(), model_arguments=args, variant=variant, seed=seed,
            epoch=epoch, val_loss=validation['loss'], val_3d_cm=validation['distance_3d_cm'],
            initial_state_sha256=initial_hash, protocol_sha256=protocol_hash)
        if save3d:
            save_checkpoint(info, d/'best_3d.pt')
        if saveloss:
            save_checkpoint(info, d/'best_loss.pt')
        save_checkpoint(dict(info, optimizer=optimizer.state_dict(), best_3d=best3d,
            best_loss=bestloss, bad=bad, history=history, rng_cpu=torch.get_rng_state(),
            rng_cuda=torch.cuda.get_rng_state_all(), rng_numpy=np.random.get_state(),
            rng_python=random.getstate()), d/'last.pt')
        atomic_json(d/'history.json', history)
        atomic_json(d/'run.json', dict(status='training', variant=variant, seed=seed, epoch=epoch,
            best_validation_3d_cm=best3d, best_validation_loss=bestloss, patience_used=bad,
            training_samples=len(ti), validation_samples=len(vi), seconds=history[-1]['seconds']))
        print('BEST3D_EPOCH', variant, seed, json.dumps(history[-1]), flush=True)
    state = json.loads((d/'run.json').read_text())
    state.update(status='complete', stop_reason='patience_3d' if bad >= 10 else 'max_epochs')
    atomic_json(d/'run.json', state)
    del model, optimizer
    torch.cuda.empty_cache()


@torch.no_grad()
def evaluate(variant, seed):
    inp.verify()
    d = run_dir(variant, seed)
    assert json.loads((d/'run.json').read_text())['status'] == 'complete'
    out = d/'evaluation'
    out.mkdir(exist_ok=True)
    ck = torch.load(d/'best_3d.pt', map_location='cpu', weights_only=True)
    assert ck['protocol_sha256'] == file_hash(inp.OUT/'protocol.json')
    history = json.loads((d/'history.json').read_text())
    assert ck['epoch'] == min(history, key=lambda e:e['val']['distance_3d_cm'])['epoch']
    model, _, _ = ft.build_model(inp.VARIANTS[variant]['scorer'], seed)
    model.load_state_dict(ck['state_dict'])
    model = model.cuda().eval()
    rows = [r for r in inp.rows() if r['split'] == 'test']
    data = inp.Dataset(rows, inp.FOLD, variant)
    active = data.usable_indices()
    labels2 = ds.train_labels()
    labels3 = {r['sample_id']:r for r in read_jsonl(ds.V2/'evaluation_only.jsonl')}
    predictions = {m:{} for m in ['global_mean', 'argmax']}
    sums = dict(kl=0., bce=0., spatial=0, views=0)
    for start in range(0, len(active), 8):
        indices = active[start:start+8]
        x, _, ids = data.batch(indices, 'cuda')
        p = model(x)
        decoded = {m:decode_prediction(p, x, m, gamma=model.gate_gamma) for m in predictions}
        labs = []
        for sid in ids:
            target = ds.valid_point(labels3.get(sid, {}).get('target_3d', {}))
            l = labels2[sid]
            labs.append(ft.label_arrays(dict(l, target_xyz=target.tolist() if target is not None else [0.,0.,0.],
                target_valid=target is not None, common_localization=target is not None and any(l['location_valid']))))
        y = {k:torch.from_numpy(np.stack([a[k] for a in labs])).cuda() for k in labs[0]}
        geometry = dict(x)
        for key in ['depth_m', 'depth_valid']:
            if key not in geometry:
                geometry[key] = torch.from_numpy(np.stack([ds.arrays(rows[k]['cache_path'])[key] for k in indices])).cuda()
        y.update(legacy_geometry(geometry))
        y['paired_localization'] = ft.targets(y, x, '2d')[1]
        _, detail = inp.loss(p, y, x, data.spec['supervision'])
        sums['kl'] += float(detail['kl'])*detail['spatial_samples']
        sums['bce'] += float(detail['inout_bce'])*detail['inout_views']
        sums['spatial'] += detail['spatial_samples']
        sums['views'] += detail['inout_views']
        for j, index in enumerate(indices):
            row, sid = rows[index], ids[j]
            target = ds.valid_point(labels3.get(sid, {}).get('target_3d', {}))
            eye = ds.valid_point(labels3.get(sid, {}).get('eye_3d', {}))
            l = labels2[sid]
            for method, dec in decoded.items():
                xyz = dec['gaze_xyz_m'][j].cpu().numpy()
                uv = dec['reprojected_uv'][j].cpu().numpy()
                prob = dec['inout_probability'][j].cpu().numpy()
                z = dec['camera_z'][j].cpu().numpy()
                assert np.isfinite(xyz).all() and np.isfinite(uv).all() and np.isfinite(prob).all()
                views = [dict(camera=view['camera'], predicted_uv=uv[v].tolist(),
                    predicted_camera_z=float(z[v]), predicted_in_front=bool(z[v]>0),
                    distance_2d=float(np.linalg.norm(uv[v]-l['uv'][v])) if l['location_valid'][v] else None,
                    inout_valid=bool(l['inout_valid'][v]), inout_gt=float(l['inout'][v]),
                    inout_probability=float(prob[v]), head_visible=view['head_bbox_xyxy'] is not None)
                    for v, view in enumerate(row['views'])]
                predictions[method][sid] = dict(sample_id=sid, status='predicted', gaze_xyz=xyz.tolist(),
                    distance_3d=float(np.linalg.norm(xyz-target)) if target is not None else None,
                    angle_degrees=ds.angle_deg(xyz-eye, target-eye) if target is not None and eye is not None else None,
                    radial_error=float(np.linalg.norm(xyz-eye)-np.linalg.norm(target-eye)) if target is not None and eye is not None else None,
                    views=views, candidate_count=int(x['query_mask'][j].sum()))
    metrics = {}
    for method, records in predictions.items():
        ordered = [records.get(r['sample_id'], dict(sample_id=r['sample_id'], status='abstained',
                   gaze_xyz=None, views=[], reason='no_supported_candidate')) for r in rows]
        w1.jsonl(out/('predictions_'+method+'.jsonl'), ordered)
        metrics[method] = metrics_for([r for r in ordered if r['status']=='predicted'], 'cm')
    kl, bce = sums['kl']/max(1,sums['spatial']), sums['bce']/max(1,sums['views'])
    atomic_json(out/'metrics.json', dict(status='complete', variant=variant, seed=seed,
        checkpoint='best_3d.pt', epoch=ck['epoch'], validation_3d_cm=ck['val_3d_cm'],
        metrics=metrics, test_loss=10*kl+bce, test_kl=kl, test_bce=bce,
        spatial_loss_samples=sums['spatial'], inout_views=sums['views'],
        test_samples=len(rows), predicted_samples=len(active), input_abstentions=len(rows)-len(active),
        all_test_ids_preserved=True, protocol_sha256=ck['protocol_sha256']))
    print('BEST3D_EVALUATED', variant, seed, metrics['global_mean']['distance_3d']['mean'], flush=True)


def aggregate():
    from .report import aggregate as report
    report()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['preflight', 'task', 'aggregate'])
    parser.add_argument('--variant', choices=inp.VARIANTS)
    parser.add_argument('--seed', type=int, choices=inp.SEEDS)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.stage == 'preflight':
        from .checks import preflight
        preflight()
    elif args.stage == 'aggregate':
        aggregate()
    else:
        assert args.variant and args.seed is not None
        d = run_dir(args.variant, args.seed)
        d.mkdir(parents=True, exist_ok=True)
        with (d/'task.lock').open('w') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            train(args.variant, args.seed)
            evaluate(args.variant, args.seed)


if __name__ == '__main__':
    main()
