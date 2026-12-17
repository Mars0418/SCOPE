"""Read-only Eq.17 normalization audit; no gaze GT, fitting or selection."""
import json
import time

import numpy as np
import torch

from cvgte.model import camera_project, sample_maps, target_distribution
from experiments.selfmvgte_paper_v2.common import atomic, digest
from . import loso_inputs as inputs
from .loso_protocol import prohibit_gaze_GT, verify

OUT = inputs.BASE / 'target_normalization_audit'


def compare(uv, delta, valid, pseudo_uv, pseudo_valid):
    target, good = target_distribution(uv, delta, valid, pseudo_uv, pseudo_valid)
    mask = valid & pseudo_valid.unsqueeze(-1)
    score = (-(uv - pseudo_uv.unsqueeze(-2)).square().sum(-1) / .01).masked_fill(~mask, -1e8)
    per_view = score.softmax(-1) * mask
    per_view = per_view / per_view.sum(-1, keepdim=True).clamp_min(1e-12)
    semantic = per_view.sum(1) / mask.any(-1).sum(1, keepdim=True).clamp_min(1)
    region = (semantic > .2 * semantic.amax(-1, keepdim=True)) & valid.any(1)
    surface_distance = delta.abs().masked_fill(~valid, 1e8).amin(1)
    # An independent float64 evaluation of the same conditional distribution.
    # Restricting logits to ROI cancels the full-volume softmax denominator.
    reference = torch.zeros_like(target, dtype=torch.float64)
    expected_good = region.any(-1)
    for i in torch.where(expected_good)[0]:
        reference[i, region[i]] = (-surface_distance[i, region[i]].double() / .05).softmax(-1)
    mass = target.sum(-1)
    return dict(actual_mass=float(mass[0]), actual_good=bool(good[0]),
                expected_good=bool(expected_good[0]), roi_points=int(region[0].sum()),
                l1_error=float((target.double() - reference).abs().sum()),
                max_error=float((target.double() - reference).abs().max()))


def synthetic():
    uv = torch.tensor([[[[0., 0.], [.5, .5]]]])
    valid = torch.ones(1, 1, 2, dtype=torch.bool)
    pseudo = torch.tensor([[[.5, .5]]])
    selected = torch.ones(1, 1, dtype=torch.bool)
    return {str(distance): compare(uv, torch.tensor([[[0., distance]]]), valid, pseudo, selected)
            for distance in [0., 2., 6.]}


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    started = time.time()
    with prohibit_gaze_GT():
        verify()
        rows = inputs.all_rows()
        trials = [(42, 0, False), (42, 1, True), (43, 1, True)]
        records = []
        anomalies = []
        for row in rows:
            sid = row['sample_id']
            a = inputs.geometry(sid)
            matrices = {k: torch.from_numpy(np.asarray(a[k], np.float32))[None]
                        for k in ['K', 'RT', 'image_hw', 'depth_m', 'scene_scale_m']}
            pseudo = torch.from_numpy(np.asarray(a['pseudo_uv'], np.float32))[None]
            selected = torch.from_numpy(np.asarray(a['pseudo_location_valid'], bool))[None]
            for seed, epoch, jitter in trials:
                points = torch.from_numpy(inputs.queries(a, sid, seed, epoch, jitter))[None]
                uv, z, valid = camera_project(points, matrices['K'], matrices['RT'], matrices['image_hw'])
                uv = torch.nan_to_num(uv, nan=-10., posinf=10., neginf=-10.)
                depth = sample_maps(matrices['depth_m'].unsqueeze(2), uv).squeeze(-1)
                valid &= torch.isfinite(depth) & (depth > 0)
                delta = torch.where(valid, (depth - z) / matrices['scene_scale_m'][:, None, None], 0.)
                result = compare(uv, delta, valid, pseudo, selected)
                record = dict(sample_id=sid, seed=seed, epoch=epoch, jitter=jitter, **result)
                records.append(record)
                if result['expected_good'] and (not result['actual_good'] or abs(result['actual_mass'] - 1) > 1e-5):
                    # Establish that omitting semantic sampling cannot explain
                    # any observed anomaly in the depth-only audit.
                    assert np.isfinite(inputs.features(row['feature_cache_path'])).all()
                    anomalies.append(record)
            if len(records) % 600 == 0:
                print('TARGET_NORMALIZATION', len(records), 'anomalies', len(anomalies), flush=True)
        expected = [r for r in records if r['expected_good']]
        report = dict(status='complete', source_sha256=digest(__file__),
            target_source_sha256=digest(__import__(target_distribution.__module__, fromlist=['x']).__file__),
            input_protocol_sha256=digest(inputs.OUT / 'protocol.json'),
            scope='Read-only pseudo-target numerical normalization; no GT access and no model/CP selection',
            samples=len(rows), cases=len(records), trials=trials,
            synthetic=synthetic(), real_anomalies=len(anomalies),
            expected_supervised=len(expected), actual_supervised=sum(r['actual_good'] for r in records),
            minimum_actual_mass=min(r['actual_mass'] for r in expected),
            maximum_l1_error=max(r['l1_error'] for r in records),
            maximum_point_error=max(r['max_error'] for r in records),
            anomalies=anomalies, no_GT_access=True, seconds=time.time() - started)
        atomic(OUT / 'records.json', records)
        atomic(OUT / 'summary.json', report)
    print('TARGET_NORMALIZATION_COMPLETE', json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
