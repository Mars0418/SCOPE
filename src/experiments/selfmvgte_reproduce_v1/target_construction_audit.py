"""Input-only decomposition of teacher coordinates, in/out and surface targets.

Four fixed combinations identify which inputs move the target distribution;
none is fitted, evaluated against GT or published as replacement supervision.
"""
import json
import time

import numpy as np
import torch

from cvgte.model import camera_project, sample_maps
from experiments.selfmvgte_paper_v2.common import atomic, digest
from experiments.selfmvgte_paper_v2.prepare import filter_pseudo
from . import loso_inputs as inputs
from . import gat_loso_inputs as main_inputs
from . import gat_loso_protocol as main_protocol
from .gat_loso_objective import target_distribution
from .loso_protocol import prohibit_gaze_GT

OUT = inputs.BASE / 'target_construction_audit'


def means(records, keys):
    return {k: float(np.mean([r[k] for r in records])) if records else None for k in keys}


def intermediate(uv, delta, valid, label_uv, label_mask, points, eye, direction):
    mask = valid & label_mask.unsqueeze(-1)
    scores = (-(uv - label_uv.unsqueeze(-2)).square().sum(-1) / .01).masked_fill(~mask, -1e8)
    each = scores.softmax(-1) * mask
    each = each / each.sum(-1, keepdim=True).clamp_min(1e-12)
    semantic = each.sum(1) / mask.any(-1).sum(1, keepdim=True).clamp_min(1)
    region = (semantic > .2 * semantic.amax(-1, keepdim=True)) & valid.any(1)
    target, good = target_distribution(uv, delta, valid, label_uv, label_mask)
    if not good.item():
        return dict(supervised=False, views=int(label_mask.sum()))
    assert abs(float(target.sum()) - 1) < 1e-6
    uniform = region.float() / region.sum(-1, keepdim=True)
    rec = dict(supervised=True, views=int(label_mask.sum()), ROI_points=int(region.sum()))
    for name, p in [('semantic', semantic), ('ROI_uniform', uniform), ('surface_ROI', target)]:
        expectation = (points * p[0, :, None]).sum(0)
        rec[name + '_axis_m'] = float((expectation - eye) @ direction)
    rec['surface_vs_uniform_shift_cm'] = 100 * (rec['surface_ROI_axis_m'] - rec['ROI_uniform_axis_m'])
    return rec


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    started = time.time()
    with prohibit_gaze_GT():
        main_protocol.verify()
        records = []
        labels = main_inputs.load_labels()
        for row in inputs.all_rows():
            sid = row['sample_id']; a = inputs.geometry(sid)
            points = torch.from_numpy(inputs.queries(a, sid))
            eye = torch.from_numpy(a['eye_xyz_m'].astype(np.float32))
            direction = torch.from_numpy(a['direction_world'].astype(np.float32))
            x = {k: torch.from_numpy(np.asarray(a[k], np.float32))[None]
                 for k in ['K', 'RT', 'image_hw', 'depth_m', 'scene_scale_m']}
            uv, z, valid = camera_project(points[None], x['K'], x['RT'], x['image_hw'])
            uv = torch.nan_to_num(uv, nan=-10., posinf=10., neginf=-10.)
            surface = sample_maps(x['depth_m'].unsqueeze(2), uv).squeeze(-1)
            valid &= torch.isfinite(surface) & (surface > 0)
            delta = torch.where(valid, (surface - z) / x['scene_scale_m'][:, None, None], 0.)
            uv_options = [np.asarray(a['pseudo_uv']), np.asarray(labels[sid]['pseudo_uv'])]
            prob_options = [np.asarray(a['pseudo_inout']), np.asarray(labels[sid]['pseudo_inout'])]
            rec = dict(sample_id=sid, scene=row['scene'], combinations={})
            for u in [0, 1]:
                for p in [0, 1]:
                    mask = filter_pseudo(a, uv_options[u], prob_options[p])
                    if u == p:
                        frozen = a['pseudo_location_valid'] if u == 0 else labels[sid]['pseudo_location_valid']
                        assert np.array_equal(mask, frozen), ('filter_changed', sid, u)
                    label_uv = torch.from_numpy(uv_options[u].astype(np.float32))[None]
                    label_mask = torch.from_numpy(mask)[None]
                    rec['combinations'][f'uv{u}_inout{p}'] = intermediate(uv, delta, valid,
                        label_uv, label_mask, points, eye, direction)
            c = rec['combinations']
            rec['all_four_supervised'] = all(v['supervised'] for v in c.values())
            if rec['all_four_supervised']:
                a0, b, c0, d = [c[k]['surface_ROI_axis_m'] for k in ['uv0_inout0', 'uv1_inout0', 'uv0_inout1', 'uv1_inout1']]
                rec['new_minus_old_cm'] = (d - a0) * 100
                rec['coordinate_contribution_cm'] = .5 * ((b - a0) + (d - c0)) * 100
                rec['inout_contribution_cm'] = .5 * ((c0 - a0) + (d - b)) * 100
                assert abs(rec['new_minus_old_cm'] - rec['coordinate_contribution_cm'] - rec['inout_contribution_cm']) < 1e-8
            rec['old_inout_positive_views'] = int((a['head_available'] & (prob_options[0] >= .5)).sum())
            rec['new_inout_positive_views'] = int((a['head_available'] & (prob_options[1] >= .5)).sum())
            records.append(rec)
            if len(records) % 200 == 0:
                print('TARGET_CONSTRUCTION', len(records), round(time.time() - started, 1), flush=True)
        result_keys = ['new_minus_old_cm', 'coordinate_contribution_cm', 'inout_contribution_cm']
        centroid_keys = ['semantic_axis_m', 'ROI_uniform_axis_m', 'surface_ROI_axis_m', 'surface_vs_uniform_shift_cm', 'ROI_points', 'views']
        by_scene = {}
        for scene in ['Commons', 'Kitchen', 'Lab', 'Shop']:
            rs = [r for r in records if r['scene'] == scene]
            common = [r for r in rs if r['all_four_supervised']]
            by_scene[scene] = dict(samples=len(rs), common=len(common), shifts=means(common, result_keys),
                old_inout_positive_views=sum(r['old_inout_positive_views'] for r in rs),
                new_inout_positive_views=sum(r['new_inout_positive_views'] for r in rs),
                combinations={key: dict(common_subset=means([r['combinations'][key] for r in common], centroid_keys),
                    supervised_samples=sum(r['combinations'][key]['supervised'] for r in rs),
                    supervised_views=sum(r['combinations'][key]['views'] for r in rs)) for key in records[0]['combinations']})
        macro = {key: float(np.mean([s['shifts'][key] for s in by_scene.values()])) for key in result_keys}
        macro['combinations'] = {key: {metric: float(np.mean([s['combinations'][key]['common_subset'][metric] for s in by_scene.values()]))
                                      for metric in centroid_keys} for key in records[0]['combinations']}
        report = dict(status='complete', samples=len(records), no_GT_access=True,
            scope='Input-only fixed 2x2 decomposition: old/new teacher coordinates (with their angular mask) x old/new inout probabilities',
            source_sha256=digest(__file__), main_protocol_sha256=digest(main_protocol.OUT / 'protocol.json'),
            geometry_protocol_sha256=digest(inputs.OUT / 'protocol.json'),
            pseudo_sha256=digest(main_protocol.OUT / 'teacher/pseudo.jsonl'),
            common_subset_samples=sum(s['common'] for s in by_scene.values()), per_scene=by_scene, macro=macro,
            selection=False, arrays_or_parameters_modified=False, seconds=time.time() - started,
            cautions=['Coordinates and their associated 30-degree angular filter change together.',
                      'Coordinate/inout contributions average both orders of replacing inputs and sum to the measured shift.',
                      'Surface versus uniform ROI compares target construction stages, not independent trained models.',
                      'Negative axial shift means a closer target along estimated GaT, not proof of error without GT.'])
        atomic(OUT / 'records.json', records); atomic(OUT / 'summary.json', report)
    print('TARGET_CONSTRUCTION_COMPLETE', json.dumps(macro), flush=True)


if __name__ == '__main__':
    main()
