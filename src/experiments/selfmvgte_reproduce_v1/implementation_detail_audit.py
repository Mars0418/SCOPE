"""Input-only audit of unresolved paper details; never edits frozen inputs/models.

Alternative bbox statistics describe sensitivity, not proposed settings selected
by MVGT test performance. Synthetic forward/gradient checks document the current
in/out wiring without fitting weights or opening gaze ground truth.
"""
import json
import time
from pathlib import Path

import numpy as np
import torch

from cvgte.geometry import ray_frustum_interval
from cvgte.preprocess import canonical_camera, undistort_pixel
from cvgte.model import sample_maps
from experiments.selfmvgte_paper_v2.common import atomic, digest
from experiments.selfmvgte_paper_v2.model import Decoder
from . import loso_inputs as inputs
from .loso_protocol import prohibit_gaze_GT

OUT = inputs.BASE / 'implementation_detail_audit_20261025'


def stats(values):
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    return dict(n=len(a), mean=float(a.mean()), minimum=float(a.min()),
                p05=float(np.percentile(a, 5)), median=float(np.median(a)),
                p95=float(np.percentile(a, 95)), maximum=float(a.max())) if len(a) else dict(n=0)


def independent_interval(eye, direction, k, rt):
    # Independent float64 half-space construction, with the same positive-Z epsilon.
    cam_eye = rt[:, :3].astype(float) @ eye.astype(float) + rt[:, 3]
    cam_dir = rt[:, :3].astype(float) @ direction.astype(float)
    h0, hd = k.astype(float) @ cam_eye, k.astype(float) @ cam_dir
    planes = np.array([[0, 0, 1], [1, 0, 0], [-1, 0, 448],
                       [0, 1, 0], [0, -1, 448]], float)
    slopes, offsets = planes @ hd, planes @ h0
    offsets[0] -= 1e-8
    lower, upper = 0., float('inf')
    for slope, offset in zip(slopes, offsets):
        if abs(slope) < 1e-12 and offset < 0:
            return None, slopes
        if slope > 1e-12:
            lower = max(lower, -offset / slope)
        elif slope < -1e-12:
            upper = min(upper, -offset / slope)
    return ((lower, upper) if upper > lower else None), slopes


def bbox_audit(row, a):
    ratios = {name: [] for name in ['bbox_median', 'bbox_mean', 'central_half_median', 'eye_patch5_median']}
    view_records = []
    for i, view in enumerate(row['views']):
        if not a['head_available'][i]:
            continue
        x1, y1, x2, y2 = view['head_bbox_xyxy']
        corners = undistort_pixel([[x1,y1],[x2,y1],[x1,y2],[x2,y2]], view, canonical_camera(view,448))
        x1,y1 = np.clip(np.floor(corners.min(0)).astype(int),0,448)
        x2,y2 = np.clip(np.ceil(corners.max(0)).astype(int),0,448)
        patch = a['depth_m'][i,y1:y2,x1:x2].astype(float)
        valid = np.isfinite(patch) & (patch > 0)
        cam_eye = a['RT'][i,:,:3] @ a['eye_xyz_m'] + a['RT'][i,:,3]
        if not valid.any() or cam_eye[2] <= 0:
            continue
        h,w = patch.shape
        inner = patch[int(.25*h):max(int(.25*h)+1,int(.75*h)), int(.25*w):max(int(.25*w)+1,int(.75*w))]
        eye_h = a['K'][i] @ cam_eye
        ex,ey = np.round(eye_h[:2]/eye_h[2]).astype(int)
        eye_patch = (a['depth_m'][i,max(0,ey-2):min(448,ey+3),max(0,ex-2):min(448,ex+3)]
                     if 0 <= ex < 448 and 0 <= ey < 448 else np.array([]))
        depths = dict(bbox_median=np.median(patch[valid]), bbox_mean=np.mean(patch[valid]))
        for name, pixels in [('central_half_median',inner),('eye_patch5_median',eye_patch)]:
            ok = np.isfinite(pixels) & (pixels > 0)
            if ok.any():
                depths[name] = np.median(pixels[ok])
        for name, depth in depths.items():
            ratios[name].append(float(cam_eye[2]/depth))
        view_records.append(dict(view=i, bbox_pixels=int(patch.size), valid_fraction=float(valid.mean()),
                                 depth_q90_to_q10=float(np.percentile(patch[valid],90)/np.percentile(patch[valid],10))))
    baseline = float(np.median(ratios['bbox_median']))
    assert abs(baseline - 1) < 1e-5, (row['sample_id'], baseline)
    return dict(scale_relative_to_current={n:float(np.median(v))/baseline for n,v in ratios.items() if v},
                participating_views={n:len(v) for n,v in ratios.items()},
                bbox_view_scale_max_min=float(max(ratios['bbox_median'])/min(ratios['bbox_median'])),
                views=view_records)


def synthetic_wiring():
    torch.manual_seed(541)
    model = Decoder().cpu().eval()
    q = 19
    points = torch.stack([torch.linspace(-.45,.45,q), torch.linspace(-.2,.3,q), torch.linspace(1,4,q)],-1)[None]
    k = torch.tensor([[4.,0,4.],[0,4.,4.],[0,0,1.]]).repeat(1,6,1,1)
    rt = torch.cat([torch.eye(3),torch.zeros(3,1)],1).repeat(1,6,1,1)
    x = dict(query_xyz_m=points,K=k,RT=rt,image_hw=torch.full((1,6,2),8.),
             scene_scale_m=torch.tensor([3.]), semantic=torch.randn(1,6,1024,8,8),
             depth_m=1+3*torch.rand(1,6,8,8))
    captured = {}
    def hook(name):
        def save(_module, args, result):
            captured[name] = dict(input=args[0].detach().clone(),output=result.detach().clone())
        return save
    handles = [getattr(model,n).register_forward_hook(hook(n)) for n in ['depth_encoder','point_head','inout_head']]
    prediction = model(x)
    for handle in handles:
        handle.remove()
    sem = sample_maps(x['semantic'],prediction['uv'])
    raw = torch.cat([sem,prediction['delta'][...,None]],-1)
    aggregate = (raw*prediction['probabilities'][:,None,:,None]*prediction['valid'][...,None]).sum(2)
    assert torch.equal(aggregate.detach(),captured['inout_head']['input'])
    # BCE reaches both encoders indirectly via P. Freezing P removes those paths.
    target = torch.tensor([[.2,.8,.3,.7,.4,.6]])
    torch.nn.functional.binary_cross_entropy(prediction['inout_probability'],target).backward()
    def gradients():
        return {name:float(sum(p.grad.abs().sum() for p in getattr(model,name).parameters() if p.grad is not None))
                for name in ['depth_encoder','point_head','inout_head']}
    full_gradients = gradients()
    model.zero_grad(set_to_none=True)
    learned = model.inout_head(aggregate.detach()).sigmoid().squeeze(-1)
    torch.nn.functional.binary_cross_entropy(learned,target).backward()
    detached_gradients = gradients()
    assert full_gradients['depth_encoder'] > 0 and full_gradients['point_head'] > 0
    assert detached_gradients['depth_encoder'] == detached_gradients['point_head'] == 0
    with torch.no_grad():
        permutation=torch.tensor([5,3,1,4,2,0])
        xp={name:(value[:,permutation] if name in ['K','RT','image_hw','semantic','depth_m'] else value)
            for name,value in x.items()}
        reordered=model(xp)
        permutation_difference=float((reordered['probabilities']-prediction['probabilities']).abs().max())
    return dict(status='passed', synthetic_only=True, shape_checks={n:{k:list(v.shape) for k,v in c.items()}
                for n,c in captured.items()}, raw_aggregate_exact_match=True,
                parameters={n:sum(p.numel() for p in getattr(model,n).parameters())
                            for n in ['depth_encoder','point_head','inout_head']},
                total_parameters=sum(p.numel() for p in model.parameters()),
                BCE_gradient_l1=full_gradients, detached_P_and_raw_input_gradient_l1=detached_gradients,
                joint_camera_permutation_max_probability_difference=permutation_difference,
                conclusion='No direct learned-depth/point-hidden feature path to inout; indirect gradients through P are present.',
                cancellation_example=dict(probabilities=[.5,.5], first_delta=[-.2,.2], second_delta=[0.,0.],
                    both_weighted_mean_delta=0., note='Equal semantics and masks make current MLP inputs identical; this does not measure actual model error.'))


def main():
    started=time.time()
    torch.set_num_threads(2)
    with prohibit_gaze_GT():
        inputs.verify()
        from . import paper_uniform_continuation as uniform
        uniform.verify()
        plan=json.loads((OUT/'plan.json').read_text())
        assert plan['script_sha256']==digest(__file__)
        assert plan['uniform_plan_sha256']==digest(uniform.BASE/'plan.json')
        records=[]
        existing={r['sample_id']:r for r in json.loads((inputs.OUT/'audit.json').read_text())}
        for row in inputs.all_rows():
            sid=row['sample_id']
            with np.load(inputs.path_for(sid)) as archive:
                a={key:archive[key] for key in ['K','RT','eye_xyz_m','direction_world','head_available',
                   'depth_m','distance_interval_m','rays_world','scene_scale_m']}
            intervals=[]; unbounded_views=0; max_difference=0.
            for k,rt in zip(a['K'],a['RT']):
                interval,slopes=independent_interval(a['eye_xyz_m'],a['direction_world'],k,rt)
                original=ray_frustum_interval(a['eye_xyz_m'],a['direction_world'],k,rt,448,448)
                assert (interval is None)==(original is None)
                if interval is None:
                    continue
                assert np.isinf(interval[1])==np.isinf(original[1])
                for x,y in zip(interval,original):
                    if np.isfinite(x):
                        max_difference=max(max_difference,abs(x-y)/max(1.,abs(x)))
                if np.isinf(interval[1]):
                    assert np.all(slopes>=-1e-12)
                    unbounded_views+=1
                intervals.append(interval)
            assert max_difference < 5e-3, (sid,max_difference)
            hi=max(v[1] for v in intervals)
            assert (not np.isfinite(hi))==existing[sid]['strict_upper_unbounded']
            lo,upper=map(float,a['distance_interval_m']); step=(upper-lo)/47
            # Reconstruct the exact existing radial DA3 cap from frozen inputs.
            yy,xx=np.mgrid[0:448:8,0:448:8]
            pixels=np.stack([xx,yy,np.ones_like(xx)],-1)
            radial=[]
            for k,rt,depth in zip(a['K'],a['RT'],a['depth_m'][:,::8,::8]):
                valid=np.isfinite(depth)&(depth>0)
                world=((pixels@np.linalg.inv(k).T)*depth[...,None]-rt[:,3])@rt[:,:3]
                radial.extend(np.linalg.norm(world[valid]-a['eye_xyz_m'],axis=-1).tolist())
            radial=np.asarray(radial)
            cap=float(np.percentile(radial,99))
            assert abs(cap-existing[sid]['cap_m'])<1e-5
            jitter_stats={}
            for seed in [42,43]:
                pts=inputs.queries(a,sid,seed,1,True).reshape(25,48,3)
                distance=np.sum((pts-a['eye_xyz_m'])*a['rays_world'][:,None],axis=-1)
                jitter_stats[str(seed)]=dict(below_head_margin=int((distance<.15-1e-6).sum()),
                    behind_eye=int((distance<0).sum()), minimum_m=float(distance.min()))
            b=bbox_audit(row,a)
            records.append(dict(sample_id=sid,scene=row['scene'],strict_unbounded=not np.isfinite(hi),
                unbounded_views=unbounded_views,independent_interval_max_relative_difference=max_difference,
                current_lower_m=lo,current_upper_m=upper,cap_active=existing[sid]['strict_upper_unbounded'] or existing[sid]['cap_m']<existing[sid]['strict_upper_m'],
                current_spacing_cm=100*step, jitter_minimum_possible_m=lo-.5*step, epoch1_jitter=jitter_stats,
                P95_over_P99=float(np.percentile(radial,95)/cap),P100_over_P99=float(radial.max()/cap),
                bbox=b))
            if len(records)%200==0:
                print('IMPLEMENTATION_AUDIT',len(records),round(time.time()-started,1),flush=True)
        wiring=synthetic_wiring()
        summary=dict(status='complete',samples=len(records),no_MVGT_GT_access=True,training_or_test_selection=False,
            inputs_or_models_modified=False,source_sha256=digest(__file__),plan_sha256=digest(OUT/'plan.json'),
            strict_unbounded_samples=sum(r['strict_unbounded'] for r in records),
            P99_cap_active_samples=sum(r['cap_active'] for r in records),
            finite_but_capped_samples=sum(r['cap_active'] and not r['strict_unbounded'] for r in records),
            independent_interval_max_relative_difference=max(r['independent_interval_max_relative_difference'] for r in records),
            upper_m=stats([r['current_upper_m'] for r in records]),spacing_cm=stats([r['current_spacing_cm'] for r in records]),
            P95_over_P99=stats([r['P95_over_P99'] for r in records]), P100_over_P99=stats([r['P100_over_P99'] for r in records]),
            jitter_possible_behind_eye_samples=sum(r['jitter_minimum_possible_m']<0 for r in records),
            jitter_actual={seed:dict(samples_below_head_margin=sum(r['epoch1_jitter'][seed]['below_head_margin']>0 for r in records),
                points_below_head_margin=sum(r['epoch1_jitter'][seed]['below_head_margin'] for r in records),
                samples_with_points_behind_eye=sum(r['epoch1_jitter'][seed]['behind_eye']>0 for r in records),
                points_behind_eye=sum(r['epoch1_jitter'][seed]['behind_eye'] for r in records)) for seed in ['42','43']},
            bbox_scale_sensitivity={name:dict(scale_ratio=stats([r['bbox']['scale_relative_to_current'][name] for r in records if name in r['bbox']['scale_relative_to_current']]),
                changed_gt_5pct=sum(abs(r['bbox']['scale_relative_to_current'].get(name,1)-1)>.05 for r in records),
                changed_gt_10pct=sum(abs(r['bbox']['scale_relative_to_current'].get(name,1)-1)>.1 for r in records),
                changed_gt_20pct=sum(abs(r['bbox']['scale_relative_to_current'].get(name,1)-1)>.2 for r in records))
                for name in ['bbox_median','bbox_mean','central_half_median','eye_patch5_median']},
            bbox_view_scale_max_min=stats([r['bbox']['bbox_view_scale_max_min'] for r in records]),
            bbox_view_scale_max_min_gt_1p2=sum(r['bbox']['bbox_view_scale_max_min']>1.2 for r in records),
            inout_wiring=wiring,seconds=time.time()-started)
        inputs.verify();uniform.verify()
        atomic(OUT/'records.json',records);atomic(OUT/'summary.json',summary)
        print('IMPLEMENTATION_COMPLETE',json.dumps(summary),flush=True)


if __name__=='__main__':
    main()
