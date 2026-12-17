"""Fixed-checkpoint diagnostics after all LOSO tests; never fit or select."""
import json
import time

import numpy as np
import torch

from experiments.selfmvgte_paper_v2.common import ROOT, atomic, digest
from cvgte.model import camera_project, sample_maps
from . import loso_inputs as inputs
from . import loso_protocol as reference
from . import gat_loso_protocol as main_protocol
from .gat_loso_objective import target_distribution
from .metrics import ap

OUT = inputs.BASE / 'posthoc_localization_audit'


def read(path):
    return json.loads(path.read_text())


def mean(values):
    return float(np.mean(values)) if values else None


def components(point, target, direction):
    difference = point - target
    along = float(difference @ direction)
    return dict(error_cm=float(np.linalg.norm(difference) * 100),
                along_abs_cm=abs(along) * 100, along_signed_cm=along * 100,
                transverse_cm=float(np.linalg.norm(difference - along * direction) * 100))


def stats(records, keys):
    return {key: mean([r[key] for r in records if r[key] is not None]) for key in keys}


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    started = time.time()
    reference.verify(); main_protocol.verify()
    bases = {'original': reference.OUT, 'gat': main_protocol.OUT}
    predictions = {}; scored = {}; source_hashes = {}
    for name, base in bases.items():
        summary = read(base / 'report/summary.json')
        assert summary['status'] == 'complete' and summary['completed'] == 8
        source_hashes[name] = dict(protocol=digest(base / 'protocol.json'), runs={})
        for seed in [42, 43]:
            predictions[name, seed] = {}; scored[name, seed] = {}
            for scene in ['Commons', 'Kitchen', 'Lab', 'Shop']:
                d = base / scene / f'seed{seed}'
                e = read(d / 'evaluation.json')
                assert e['checkpoint_sha256'] == digest(d / 'best_loss.pt')
                assert e['protocol_sha256'] == source_hashes[name]['protocol']
                predictions[name, seed].update(read(d / 'predictions.json'))
                scored[name, seed].update({r['sample_id']: r for r in read(d / 'scored_predictions.json')})
                source_hashes[name]['runs'][f'{scene}_{seed}'] = {
                    n: digest(d / n) for n in ['evaluation.json', 'predictions.json', 'scored_predictions.json']}
    labels = {r['sample_id']: r for r in map(json.loads, (main_protocol.OUT / 'teacher/pseudo.jsonl').read_text().splitlines())}
    gtpath = ROOT / 'outputs/mvgt_preprocessed_full_v2/evaluation_only.jsonl'
    truth = {r['sample_id']: r for r in map(json.loads, gtpath.read_text().splitlines())}
    target_records = []; model_records = []; view_records = []
    rows = inputs.all_rows()
    for row in rows:
        sid = row['sample_id']; a = inputs.geometry(sid); gt = truth[sid]
        # Confirm the simplified geometry-only projection masks equal those
        # used by the decoder; all semantic values must be finite.
        assert np.isfinite(inputs.features(row['feature_cache_path'])).all(), sid
        points = inputs.queries(a, sid)
        x = {k: torch.from_numpy(np.asarray(a[k], np.float32))[None]
             for k in ['K', 'RT', 'image_hw', 'depth_m', 'scene_scale_m']}
        uv, z, valid = camera_project(torch.from_numpy(points)[None], x['K'], x['RT'], x['image_hw'])
        uv = torch.nan_to_num(uv, nan=-10., posinf=10., neginf=-10.)
        surface = sample_maps(x['depth_m'].unsqueeze(2), uv).squeeze(-1)
        valid &= torch.isfinite(surface) & (surface > 0)
        delta = torch.where(valid, (surface - z) / x['scene_scale_m'][:, None, None], 0.)
        target = np.asarray(gt['target_3d']['xyz_m'], float) * .01 if gt['target_3d']['valid'] else None
        target_rec = dict(sample_id=sid, scene=row['scene'], valid_GT=target is not None,
                          near_m=float(a['distance_interval_m'][0]), far_m=float(a['distance_interval_m'][1]))
        eye = a['eye_xyz_m'].astype(float); direction = a['direction_world'].astype(float)
        assert abs(np.linalg.norm(direction) - 1) < 1e-5
        if target is not None:
            vector = target - eye
            target_rec.update(GT_radius_m=float(np.linalg.norm(vector)),
                nearest_sample_cm=float(np.linalg.norm(points - target, axis=-1).min() * 100),
                central_ray_oracle_cm=float(np.linalg.norm(vector - max(0., float(vector @ direction)) * direction) * 100))
        for name, label in [('original', a), ('gat', labels[sid])]:
            puv = torch.from_numpy(np.asarray(label['pseudo_uv'], np.float32))[None]
            pmask = torch.from_numpy(np.asarray(label['pseudo_location_valid'], bool))[None]
            q, good = target_distribution(uv, delta, valid, puv, pmask)
            assert not good.item() or abs(float(q.sum()) - 1) < 1e-6
            rec = dict(supervised=bool(good.item()), location_views=int(pmask.sum()))
            if good.item():
                probability = q[0].numpy()
                expectation = (points * probability[:, None]).sum(0)
                rec.update(expected_radius_m=float(np.linalg.norm(expectation - eye)),
                    entropy=float(-(q * q.clamp_min(1e-12).log()).sum()),
                    points_with_mass=int((q > 0).sum()))
                if target is not None:
                    rec.update(components(expectation, target, direction))
            target_rec[name] = rec
        target_records.append(target_rec)
        for name in bases:
            for seed in [42, 43]:
                pred = predictions[name, seed][sid]
                point = np.asarray(pred['gaze_xyz_m'], float)
                rec = dict(sample_id=sid, scene=row['scene'], method=name, seed=seed,
                           predicted_radius_m=float(np.linalg.norm(point - eye)))
                if target is not None:
                    rec.update(components(point, target, direction))
                    assert abs(rec['error_cm'] - scored[name, seed][sid]['distance_3d_cm']) < 1e-8
                    model_records.append(rec)
                puv, pz, _ = camera_project(torch.tensor(point[None, None], dtype=torch.float32), x['K'], x['RT'], x['image_hw'])
                gate = ((torch.sigmoid(10 * puv) * torch.sigmoid(10 * (1 - puv))).prod(-1) * torch.sigmoid(10 * pz))[0, :, 0].numpy()
                for i, view in enumerate(scored[name, seed][sid]['views']):
                    if not view['inout_valid']:
                        continue
                    probability = view['probability']
                    # Derived division is diagnostic only; never replace the
                    # stored probability used by the published frozen report.
                    view_records.append(dict(sample_id=sid, scene=row['scene'], method=name, seed=seed,
                        head_visible=view['head_visible'], inside=view['inside'], probability=probability,
                        gate=float(gate[i]), learned_ratio=min(1., probability / max(float(gate[i]), 1e-30)),
                        gate_small=bool(gate[i] < 1e-6)))
        if len(target_records) % 200 == 0:
            print('POSTHOC_LOCALIZATION', len(target_records), round(time.time() - started, 1), flush=True)
    per_scene = {}; component_keys = ['error_cm', 'along_abs_cm', 'along_signed_cm', 'transverse_cm']
    for scene in ['Commons', 'Kitchen', 'Lab', 'Shop']:
        rs = [r for r in target_records if r['scene'] == scene]
        common = [r for r in rs if r['valid_GT'] and r['original']['supervised'] and r['gat']['supervised']]
        sc = dict(samples=len(rs), common_target_supervision_samples=len(common),
            oracle_diagnostics=stats([r for r in rs if r['valid_GT']], ['nearest_sample_cm', 'central_ray_oracle_cm', 'GT_radius_m']),
            targets={}, models={}, inout={})
        for name in bases:
            sc['targets'][name] = dict(supervised=sum(r[name]['supervised'] for r in rs),
                total_location_views=sum(r[name]['location_views'] for r in rs),
                common_subset=stats([r[name] for r in common], component_keys + ['expected_radius_m', 'entropy']))
            sc['models'][name] = {str(seed): stats([r for r in model_records if r['scene'] == scene and r['method'] == name and r['seed'] == seed],
                                                   component_keys + ['predicted_radius_m']) for seed in [42, 43]}
            sc['inout'][name] = {}
            for seed in [42, 43]:
                vs = [r for r in view_records if r['scene'] == scene and r['method'] == name and r['seed'] == seed]
                sc['inout'][name][str(seed)] = dict(views=len(vs), tiny_gates=sum(r['gate_small'] for r in vs),
                    **{key + '_AP': ap([r['inside'] for r in vs], [r[key] for r in vs]) for key in ['probability', 'gate', 'learned_ratio']})
        per_scene[scene] = sc
    macro = {'targets': {}, 'models': {}, 'inout': {}, 'oracle_diagnostics': {}}
    for key in ['nearest_sample_cm', 'central_ray_oracle_cm', 'GT_radius_m']:
        macro['oracle_diagnostics'][key] = mean([s['oracle_diagnostics'][key] for s in per_scene.values()])
    for name in bases:
        macro['targets'][name] = {k: mean([s['targets'][name]['common_subset'][k] for s in per_scene.values()])
                                  for k in component_keys + ['expected_radius_m', 'entropy']}
        macro['models'][name] = {k: mean([s['models'][name][str(seed)][k] for s in per_scene.values() for seed in [42, 43]])
                                 for k in component_keys + ['predicted_radius_m']}
        macro['inout'][name] = {k: mean([s['inout'][name][str(seed)][k] for s in per_scene.values() for seed in [42, 43]])
                                for k in ['probability_AP', 'gate_AP', 'learned_ratio_AP']}
        expected = read(bases[name] / 'report/summary.json')['table']
        assert abs(macro['models'][name]['error_cm'] - expected['distance_3d_cm']['mean']) < 1e-8
        assert abs(macro['inout'][name]['probability_AP'] - expected['inout_ap']['mean']) < 1e-8
    report = dict(status='complete', scope='Post-hoc fixed-model error diagnosis; no new training, checkpoint selection or test-guided parameter choice',
        source_sha256=digest(__file__), sources=source_hashes, GT_sha256=digest(gtpath),
        pseudo_sha256=digest(main_protocol.OUT / 'teacher/pseudo.jsonl'), samples=len(rows),
        per_scene=per_scene, macro=macro, seconds=time.time() - started,
        cautions=['Target centroids compare only common spatial-supervision samples, not all test samples.',
                  'Closest candidate is an oracle reference, not a lower bound for a convex expectation over candidates.',
                  'Along/transverse errors are non-additive projections of the same 3D error.',
                  'Learned probability is derived by division; gates below 1e-6 are counted and may lose numerical precision.',
                  'Post-hoc diagnostic scores cannot be used to select a new teacher, checkpoint or hyperparameter.'])
    atomic(OUT / 'target_records.json', target_records)
    atomic(OUT / 'model_records.json', model_records)
    atomic(OUT / 'summary.json', report)
    print('POSTHOC_COMPLETE', json.dumps(macro), flush=True)


if __name__ == '__main__':
    main()
