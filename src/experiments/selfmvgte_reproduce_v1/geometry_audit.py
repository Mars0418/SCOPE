"""Read-only geometry audit and fixed off-the-shelf GaT benchmark.

The depth/bounds section uses inputs only. GT is used solely to score the
already-frozen GaT and eye estimators, never to alter a geometric input.
"""
import json
import time
from pathlib import Path

import numpy as np

from experiments.selfmvgte_paper_v2.common import ROOT, rows, cache_path, atomic, digest
from cvgte.geometry import ray_frustum_interval
from cvgte.preprocess import canonical_camera, undistort_pixel
from .metrics import angle

OUT = ROOT / 'outputs/selfmvgte_reproduce_v1/geometry_audit'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    gtfile = ROOT/'outputs/mvgt_preprocessed_full_v2/evaluation_only.jsonl'
    labels = {r['sample_id']:r for r in map(json.loads,gtfile.read_text().splitlines())}
    limits = json.loads((ROOT/'outputs/selfmvgte_paper_v2/finite_bounds.json').read_text())['intervals']
    records = []
    started = time.time()
    for row in rows():
        sid = row['sample_id']
        with np.load(cache_path(row)) as z:
            a = {k:z[k] for k in ['K','RT','eye_xyz_m','direction_world','head_available','camera_directions_gat','depth_m','eye_methods']}
        eye = a['eye_xyz_m']; k = a['K']; rt = a['RT']; direction = a['direction_world']
        intervals = [ray_frustum_interval(eye,direction,K,RT,448,448) for K,RT in zip(k,rt)]
        intervals = [x for x in intervals if x is not None]
        assert intervals
        lo = max(.15,min(x[0] for x in intervals)); hi = max(x[1] for x in intervals)
        ratios = []
        for i,v in enumerate(row['views']):
            if not a['head_available'][i]:
                continue
            x1,y1,x2,y2 = v['head_bbox_xyxy']
            c = undistort_pixel([[x1,y1],[x2,y1],[x1,y2],[x2,y2]],v,canonical_camera(v,448))
            x1,y1 = np.clip(np.floor(c.min(0)).astype(int),0,448)
            x2,y2 = np.clip(np.ceil(c.max(0)).astype(int),0,448)
            patch = a['depth_m'][i,y1:y2,x1:x2].astype(float)
            valid = np.isfinite(patch)&(patch>0)
            zeye = (rt[i,:,:3]@eye+rt[i,:,3])[2]
            if valid.any() and zeye>0:
                ratios.append(float(zeye/np.median(patch[valid])))
        assert ratios
        rec = dict(sample_id=sid,scene=row['scene'],strict_eq7_unbounded=not np.isfinite(hi),
            strict_eq7_lo_m=float(lo),strict_eq7_hi_m=float(hi) if np.isfinite(hi) else None,
            existing_P_bound_m=limits[str(cache_path(row))][1],
            bbox_median_depth_scale_relative_to_P=float(np.median(ratios)),
            bbox_depth_sampling_note='audit of median valid depth inside undistorted bbox; paper does not specify the pooling statistic',
            eye_methods=a['eye_methods'].tolist(),gat_multi_angle=None,gat_single_angles=[],eye_error_cm=None)
        gt = labels[sid]
        if gt['eye_3d']['valid']:
            gt_eye = np.asarray(gt['eye_3d']['xyz_m'])*.01
            rec['eye_error_cm'] = float(np.linalg.norm(eye-gt_eye)*100)
            if gt['target_3d']['valid']:
                gt_gaze = np.asarray(gt['target_3d']['xyz_m'])*.01-gt_eye
                rec['gat_multi_angle'] = angle(direction,gt_gaze)
                ids = np.flatnonzero(a['head_available'])
                assert len(ids)==len(a['camera_directions_gat'])
                for i,g in zip(ids,a['camera_directions_gat']):
                    world = rt[i,:,:3].T@(g*np.array([-1.,-1.,1.]))
                    rec['gat_single_angles'].append(angle(world,gt_gaze))
        records.append(rec)
        if len(records)%200==0:
            print('GEOMETRY_AUDIT',len(records),round(time.time()-started,1),flush=True)
    def stats(values):
        return dict(n=len(values),mean=float(np.mean(values)),percentiles=np.percentile(values,[0,50,90,95,99,100]).tolist())
    per_scene = {}
    for scene in sorted({r['scene'] for r in records}):
        a = [r for r in records if r['scene']==scene]
        per_scene[scene] = dict(gat_multi=stats([r['gat_multi_angle'] for r in a if r['gat_multi_angle'] is not None]),
            gat_single=stats([x for r in a for x in r['gat_single_angles']]),
            eye=stats([r['eye_error_cm'] for r in a if r['eye_error_cm'] is not None]))
    summary = dict(status='complete',samples=len(records),source_sha256=digest(__file__),gt_sha256=digest(gtfile),
        strict_eq7_unbounded=sum(r['strict_eq7_unbounded'] for r in records),
        strict_eq7_finite_bounds=stats([r['strict_eq7_hi_m'] for r in records if r['strict_eq7_hi_m'] is not None]),
        head_bbox_scale_ratio=stats([r['bbox_median_depth_scale_relative_to_P'] for r in records]),
        per_scene=per_scene,gat_multi_macro_degrees=float(np.mean([r['gat_multi']['mean'] for r in per_scene.values()])),
        gat_single_macro_degrees=float(np.mean([r['gat_single']['mean'] for r in per_scene.values()])),
        paper_fixed_prior_targets=dict(gat_single_degrees=24.34,gat_multi_degrees=13.28),
        inputs_modified=False,seconds=time.time()-started)
    atomic(OUT/'records.json',records);atomic(OUT/'summary.json',summary)
    print('GEOMETRY_COMPLETE',json.dumps(summary),flush=True)


if __name__=='__main__':
    main()
