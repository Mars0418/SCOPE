"""Verify stable Eq.17 against analytic gradients and frozen real inputs."""
import json
import math
import time

import numpy as np
import torch

from cvgte.model import camera_project, sample_maps, target_distribution as old_target
from experiments.selfmvgte_paper_v2.common import atomic, digest
from . import gat_loso_objective as objective
from . import loso_inputs as inputs
from .loso_protocol import prohibit_gaze_GT, verify

OUT = inputs.BASE / 'stable_target_preflight'


def analytic():
    uv = torch.tensor([[[[0., 0.], [.5, .5]]]])
    valid = torch.ones(1, 1, 2, dtype=torch.bool)
    pseudo = torch.tensor([[[.5, .5]]])
    selected = torch.ones(1, 1, dtype=torch.bool)
    cases = []
    for distance in [0., 2., 6.]:
        delta = torch.tensor([[[0., distance]]])
        q, good = objective.target_distribution(uv, delta, valid, pseudo, selected)
        assert good.item() and torch.equal(q, torch.tensor([[0., 1.]]))
        logits = torch.zeros(1, 2, requires_grad=True)
        inside = torch.zeros(1, 1, requires_grad=True)
        p = dict(uv=uv, delta=delta, valid=valid, log_probabilities=logits.log_softmax(-1),
                 inout_probability=inside.sigmoid())
        y = dict(pseudo_uv=pseudo, pseudo_location_valid=selected,
                 pseudo_inout=torch.tensor([[.75]]), pseudo_inout_valid=selected)
        value, detail = objective.loss(p, {}, y, 'pseudo')
        value.backward()
        assert abs(float(value.detach()) - 11 * math.log(2)) < 1e-6
        assert torch.allclose(logits.grad, torch.tensor([[5., -5.]]))
        assert torch.allclose(inside.grad, torch.tensor([[-.25]]))
        cases.append(dict(depth_difference=distance, target=q.tolist(), loss=float(value.detach()),
                          spatial_gradient=logits.grad.tolist(), inout_gradient=inside.grad.tolist()))
    for mask, labels in [(torch.zeros_like(valid), selected), (valid, torch.zeros_like(selected))]:
        q, good = objective.target_distribution(uv, delta, mask, pseudo, labels)
        assert not good.item() and torch.equal(q, torch.zeros_like(q)) and torch.isfinite(q).all()
    return cases


def main():
    torch.set_num_threads(2)
    started = time.time()
    with prohibit_gaze_GT():
        verify()
        cases = analytic()
        count = supervised = 0
        max_point = max_l1 = max_mass = 0.
        trials = [(42, 0, False), (42, 1, True), (43, 1, True)]
        rows = inputs.all_rows()
        with torch.no_grad():
            for row in rows:
                sid = row['sample_id']
                a = inputs.geometry(sid)
                x = {k: torch.from_numpy(np.asarray(a[k], np.float32))[None]
                     for k in ['K', 'RT', 'image_hw', 'depth_m', 'scene_scale_m']}
                pseudo = torch.from_numpy(np.asarray(a['pseudo_uv'], np.float32))[None]
                selected = torch.from_numpy(np.asarray(a['pseudo_location_valid'], bool))[None]
                for seed, epoch, jitter in trials:
                    points = torch.from_numpy(inputs.queries(a, sid, seed, epoch, jitter))[None]
                    uv, z, valid = camera_project(points, x['K'], x['RT'], x['image_hw'])
                    uv = torch.nan_to_num(uv, nan=-10., posinf=10., neginf=-10.)
                    depth = sample_maps(x['depth_m'].unsqueeze(2), uv).squeeze(-1)
                    valid &= torch.isfinite(depth) & (depth > 0)
                    delta = torch.where(valid, (depth - z) / x['scene_scale_m'][:, None, None], 0.)
                    old, old_good = old_target(uv, delta, valid, pseudo, selected)
                    new, new_good = objective.target_distribution(uv, delta, valid, pseudo, selected)
                    assert torch.equal(old_good, new_good), (sid, seed, epoch, 'supervision_mask_changed')
                    assert torch.isfinite(new).all()
                    if new_good.item():
                        supervised += 1
                        max_mass = max(max_mass, abs(float(new.sum()) - 1))
                    else:
                        assert torch.equal(new, torch.zeros_like(new))
                    difference = (old - new).abs()
                    max_point = max(max_point, float(difference.max()))
                    max_l1 = max(max_l1, float(difference.sum()))
                    assert float(difference.max()) < 2e-6 and float(difference.sum()) < 1e-5, (sid, seed, epoch)
                    count += 1
                if count % 600 == 0:
                    print('STABLE_TARGET_CHECK', count, max_point, max_l1, flush=True)
        assert count == 6450 and max_mass < 1e-6
        report = dict(status='passed', objective_source_sha256=digest(objective.__file__),
            preflight_source_sha256=digest(__file__), input_protocol_sha256=digest(inputs.OUT / 'protocol.json'),
            old_target_source_sha256=digest(__import__(old_target.__module__, fromlist=['x']).__file__),
            samples=len(rows), cases=count, supervised=supervised, trials=trials,
            maximum_point_difference=max_point, maximum_l1_difference=max_l1,
            maximum_normalization_error=max_mass, analytic_cases=cases,
            empty_ROI_is_zero=True, no_GT_access=True,
            scope='Equivalent Eq17 target on frozen real inputs, repaired underflow examples, independently known KL/BCE gradients',
            seconds=time.time() - started)
        atomic(OUT / 'summary.json', report)
    print('STABLE_TARGET_PREFLIGHT_PASSED', json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
