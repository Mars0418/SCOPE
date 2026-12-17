"""Input-only Eq14 support and pseudo-label/gate compatibility diagnostics.

The all-Q alternative reads Eq14 literally while retaining the frozen Eq15
surface support. It is not asserted to be the unpublished author code, is not
scored against GT, and does not replace any training target or checkpoint.
"""
import json
import time

import numpy as np
import torch

from cvgte.model import camera_project, sample_maps
from experiments.selfmvgte_paper_v2.common import atomic, digest
from . import loso_inputs as inputs
from . import gat_loso_inputs as main_inputs
from . import gat_loso_protocol as protocol
from .gat_loso_objective import target_distribution
from .loso_protocol import prohibit_gaze_GT

OUT = inputs.BASE / 'semantic_domain_audit'
SCENES = ['Commons', 'Kitchen', 'Lab', 'Shop']


def all_q_target(uv, delta, valid, label_uv, label_mask):
    # No candidate projection mask inside Eq14; retain accepted pseudo views.
    each = (-(uv - label_uv.unsqueeze(-2)).square().sum(-1) / .01).softmax(-1)
    semantic = (each * label_mask.unsqueeze(-1)).sum(1)
    semantic /= label_mask.sum(1, keepdim=True).clamp_min(1)
    region = (semantic > .2 * semantic.amax(-1, keepdim=True)) & valid.any(1)
    good = region.any(-1)
    distance = delta.abs().masked_fill(~valid, torch.inf).amin(1)
    scores = (-distance / .05).masked_fill(~region, -torch.inf)
    scores = torch.where(good[:, None], scores, torch.zeros_like(scores))
    q = scores.softmax(-1) * region
    return q, good, each


def mean(values):
    return float(np.mean(values)) if values else None


def stats(records, keys):
    return {k: mean([r[k] for r in records if k in r]) for k in keys}


def unit_check():
    uv = torch.tensor([[[[.1, .1], [.2, .4], [.7, .8]],
                        [[.2, .3], [.4, .5], [.6, .7]]]])
    delta = torch.tensor([[[0., .1, .2], [.15, .12, .08]]])
    valid = torch.ones(1, 2, 3, dtype=torch.bool)
    label = torch.tensor([[[.2, .2], [.5, .6]]])
    mask = torch.ones(1, 2, dtype=torch.bool)
    q, good, _ = all_q_target(uv, delta, valid, label, mask)
    ref, ref_good = target_distribution(uv, delta, valid, label, mask)
    assert torch.equal(good, ref_good) and torch.allclose(q, ref, atol=1e-7)
    q, good, _ = all_q_target(uv, delta, valid, label, torch.zeros_like(mask))
    assert not good.any() and not q.any()
    # Conditioning the probability of [1,2,3] on its first two entries must
    # multiply retained probabilities by the reciprocal retained mass.
    p = torch.tensor([1., 2., 3.]).softmax(0)
    conditional = torch.tensor([1., 2.]).softmax(0)
    assert torch.allclose(conditional, p[:2] / p[:2].sum())


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    started = time.time()
    unit_check()
    with prohibit_gaze_GT():
        protocol.verify()
        labels = main_inputs.load_labels()
        samples, views = [], []
        for row in inputs.all_rows():
            sid = row['sample_id']; a = inputs.geometry(sid)
            points = torch.from_numpy(inputs.queries(a, sid))[None]
            eye = torch.from_numpy(a['eye_xyz_m'].astype(np.float32))
            direction = torch.from_numpy(a['direction_world'].astype(np.float32))
            x = {k: torch.from_numpy(np.asarray(a[k], np.float32))[None]
                 for k in ['K', 'RT', 'image_hw', 'depth_m', 'scene_scale_m']}
            uv, z, valid = camera_project(points, x['K'], x['RT'], x['image_hw'])
            assert torch.isfinite(uv).all(), ('nonfinite_projection', sid)
            surface = sample_maps(x['depth_m'].unsqueeze(2), uv).squeeze(-1)
            valid &= torch.isfinite(surface) & (surface > 0)
            delta = torch.where(valid, (surface - z) / x['scene_scale_m'][:, None, None], 0.)
            for method, lab in [('original', a), ('gat', labels[sid])]:
                puv = torch.from_numpy(np.asarray(lab['pseudo_uv'], np.float32))[None]
                mask = torch.from_numpy(np.asarray(lab['pseudo_location_valid'], bool))[None]
                q, good = target_distribution(uv, delta, valid, puv, mask)
                alt, alt_good, each = all_q_target(uv, delta, valid, puv, mask)
                rec = dict(sample_id=sid, scene=row['scene'], method=method,
                           current_supervised=bool(good.item()), all_Q_supervised=bool(alt_good.item()))
                if good.item():
                    assert abs(float(q.sum()) - 1) < 1e-6
                    expectation = (points * q[..., None]).sum(1)
                    guv, gz, _ = camera_project(expectation[:, None], x['K'], x['RT'], x['image_hw'])
                    gate = ((torch.sigmoid(10 * guv) * torch.sigmoid(10 * (1 - guv))).prod(-1)
                            * torch.sigmoid(10 * gz))[0, :, 0]
                    rec['current_axis_m'] = float((expectation[0] - eye) @ direction)
                if alt_good.item():
                    assert abs(float(alt.sum()) - 1) < 1e-6
                if good.item() and alt_good.item():
                    alt_expectation = (points * alt[..., None]).sum(1)
                    rec['all_Q_minus_current_axis_cm'] = float((alt_expectation[0] - expectation[0]) @ direction) * 100
                    rec['target_TV'] = float((alt - q).abs().sum()) * .5
                    rec['ROI_disagreement_points'] = int(((q > 0) != (alt > 0)).sum())
                samples.append(rec)
                for i in range(6):
                    if not a['head_available'][i]:
                        continue
                    accepted = bool(mask[0, i])
                    prob = float(lab['pseudo_inout'][i])
                    support = valid[0, i]
                    v = dict(sample_id=sid, scene=row['scene'], method=method, view=i,
                             teacher_probability=prob, predicted_positive=prob >= .5,
                             accepted_for_location=accepted,
                             positive_rejected_by_direction=bool(prob >= .5 and not accepted),
                             candidate_support_fraction=float(support.float().mean()))
                    if accepted:
                        retained = float(each[0, i, support].sum())
                        v['all_Q_mass_inside_support'] = retained
                        v['discarded_mass_over_half'] = retained < .5
                        v['support_below_ten_percent'] = float(support.float().mean()) < .1
                        v['behind_camera_all_Q_mass'] = float(each[0, i, z[0, i] <= 0].sum())
                        if support.any():
                            v['closest_candidate_pseudo_2d'] = float(torch.linalg.vector_norm(uv[0, i, support] - puv[0, i], dim=-1).min())
                    if good.item():
                        g = float(gate[i])
                        v['gate_at_target_expectation'] = g
                        v['teacher_exceeds_gate_by_point1'] = prob > g + .1
                        v['positive_and_gate_under_one_millionth'] = bool(prob >= .5 and g < 1e-6)
                        # At P=target, learned in/out lies in [0,1], so final
                        # probability cannot exceed g. Report best attainable
                        # BCE minus the unconstrained Bernoulli entropy.
                        t = np.clip(prob, 1e-12, 1 - 1e-12)
                        best = np.clip(min(prob, g), 1e-12, 1 - 1e-12)
                        v['gate_BCE_excess_at_KL_minimum'] = float(t * np.log(t / best) + (1-t) * np.log((1-t) / (1-best)))
                    views.append(v)
            if len(samples) % 400 == 0:
                print('SEMANTIC_DOMAIN', len(samples) // 2, round(time.time() - started, 1), flush=True)
        sample_keys = ['all_Q_minus_current_axis_cm', 'target_TV', 'ROI_disagreement_points']
        view_keys = ['teacher_probability', 'predicted_positive', 'positive_rejected_by_direction',
                     'candidate_support_fraction', 'all_Q_mass_inside_support', 'discarded_mass_over_half',
                     'support_below_ten_percent', 'behind_camera_all_Q_mass', 'closest_candidate_pseudo_2d',
                     'teacher_exceeds_gate_by_point1', 'positive_and_gate_under_one_millionth',
                     'gate_BCE_excess_at_KL_minimum']
        result = {}
        for method in ['original', 'gat']:
            by_scene = {}
            for scene in SCENES:
                rs = [r for r in samples if r['scene'] == scene and r['method'] == method]
                vs = [v for v in views if v['scene'] == scene and v['method'] == method]
                by_scene[scene] = dict(samples=len(rs), head_views=len(vs),
                    current_supervised=sum(r['current_supervised'] for r in rs),
                    all_Q_supervised=sum(r['all_Q_supervised'] for r in rs),
                    common_supervised=sum('target_TV' in r for r in rs),
                    accepted_location_views=sum(v['accepted_for_location'] for v in vs),
                    sample_means=stats(rs, sample_keys), view_means=stats(vs, view_keys),
                    view_metric_denominators={k: sum(k in v for v in vs) for k in view_keys})
            result[method] = dict(per_scene=by_scene,
                sample_macro={k: mean([s['sample_means'][k] for s in by_scene.values()]) for k in sample_keys},
                view_macro={k: mean([s['view_means'][k] for s in by_scene.values()]) for k in view_keys})
        summary = dict(status='complete', no_GT_access=True, no_training=True, selection=False,
            source_sha256=digest(__file__), protocol_sha256=digest(protocol.OUT / 'protocol.json'),
            pseudo_sha256=digest(protocol.OUT / 'teacher/pseudo.jsonl'), samples=2150,
            interpretation='Eq14 domain sensitivity and fixed-input gate compatibility, not accuracy or causal attribution of final model error',
            all_Q_disclosure='Includes all finite candidate projections in Eq14, including behind-camera projections; Eq15/17 retain original valid surface support. Paper does not specify invalid-projection handling.',
            gate_disclosure='Excess BCE evaluated at KL-optimal P, not at trained model predictions; this is expected possible conflict under noisy labels, not proof of an implementation bug.',
            mean_rule='Within-scene means on each named available subset, then equal four-scene macro. Current/all-Q displacement only on common supervised samples.',
            results=result, seconds=time.time()-started)
        atomic(OUT / 'samples.json', samples)
        atomic(OUT / 'views.json', views)
        atomic(OUT / 'summary.json', summary)
    print('SEMANTIC_DOMAIN_COMPLETE', json.dumps({k: v['sample_macro'] for k, v in result.items()}), flush=True)


if __name__ == '__main__':
    main()
