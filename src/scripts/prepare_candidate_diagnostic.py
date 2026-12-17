#!/usr/bin/env python
"""Evaluation-only candidate coverage. Never used for filtering or model input."""
import argparse
import json
from pathlib import Path
import numpy as np
from cvgte.geometry import unit
from cvgte.preprocess import read_jsonl, write_json_atomic

def distribution(values):
    x=np.asarray(values,float)
    return {'n':len(x),'mean':float(x.mean()) if len(x) else None,
            'median':float(np.median(x)) if len(x) else None,
            'p90':float(np.percentile(x,90)) if len(x) else None,
            'p95':float(np.percentile(x,95)) if len(x) else None,
            'max':float(x.max()) if len(x) else None}

p=argparse.ArgumentParser()
p.add_argument('--index',required=True)
p.add_argument('--output',required=True)
a=p.parse_args();root=Path(a.index)
config=json.loads((root/'provenance.json').read_text())['configuration']
degrees=config['spread_degrees'];tangent=np.tan(np.deg2rad(degrees))
labels={r['sample_id']:r for r in read_jsonl(root/'evaluation_only.jsonl')}
rows=[r for r in read_jsonl(root/'manifest.jsonl') if r['split']=='test']
records=[];invalid=[]
for row in rows:
    gt=labels[row['sample_id']]['target_3d']
    if not gt['valid']:
        invalid.append(row['sample_id']);continue
    with np.load(row['cache_path'],allow_pickle=False) as cache:
        eye=cache['eye_xyz_m'].astype(float)
        direction=unit(cache['direction_world'])
        points=cache['query_xyz_m'].astype(float)
        interval=cache['distance_interval_m'].astype(float)
        scale=float(cache['scene_scale_m'])
    target=np.asarray(gt['xyz_m'],float)
    vector=target-eye;distance=float(np.linalg.norm(vector))
    if distance<1e-10:
        invalid.append(row['sample_id']);continue
    reference=np.array([0.,1.,0.])
    if abs(direction@reference)>.99:reference=np.array([1.,0.,0.])
    right=unit(np.cross(direction,reference));up=unit(np.cross(right,direction))
    forward=float(direction@vector)
    horizontal=float(right@vector/forward) if abs(forward)>1e-12 else None
    vertical=float(up@vector/forward) if abs(forward)>1e-12 else None
    cone=bool(forward>0 and horizontal is not None and abs(horizontal)<=tangent+1e-7 and abs(vertical)<=tangent+1e-7)
    radial=bool(interval[0]-1e-7<=distance<=interval[1]+1e-7)
    nearest=float(np.linalg.norm(points-target[None],axis=-1).min())
    angle=float(np.rad2deg(np.arccos(np.clip(unit(vector)@direction,-1,1))))
    records.append({'sample_id':row['sample_id'],'direction_error_deg':angle,
                    'square_tangent_horizontal':horizontal,'square_tangent_vertical':vertical,
                    'direction_in_continuous_square_cone':cone,'radius_in_sample_interval':radial,
                    'target_in_continuous_query_support':cone and radial,
                    'target_radius':distance,'distance_interval':interval.tolist(),
                    'nearest_discrete_candidate_distance':nearest,
                    'nearest_discrete_candidate_distance_over_scene_scale':nearest/scale})
n=len(records)
value={'evaluation_only':True,'test_input_samples':len(rows),'valid_GT3D_samples':n,
       'invalid_or_degenerate_GT3D_samples':len(invalid),'invalid_sample_ids':invalid,
       'coordinate_unit':'raw_calibration_unit','cone_spread_each_square_axis_degrees':degrees,
       'square_cone_corner_angle_degrees':float(np.rad2deg(np.arctan(np.sqrt(2)*tangent))),
       'cone_definition':'positive forward component and abs(right/forward), abs(up/forward) <= tan(spread); radius within stored interval for full support',
       'direction_cone_supported':sum(r['direction_in_continuous_square_cone'] for r in records),
       'radial_interval_supported':sum(r['radius_in_sample_interval'] for r in records),
       'continuous_query_supported':sum(r['target_in_continuous_query_support'] for r in records),
       'continuous_query_supported_fraction':sum(r['target_in_continuous_query_support'] for r in records)/n if n else None,
       'direction_error_degrees':distribution([r['direction_error_deg'] for r in records]),
       'nearest_candidate_distance_raw':distribution([r['nearest_discrete_candidate_distance'] for r in records]),
       'nearest_candidate_distance_normalized':distribution([r['nearest_discrete_candidate_distance_over_scene_scale'] for r in records]),
       'nearestQ_is_not_prediction_error_lower_bound':True,
       'note':'Softmax expectation can lie between points in their convex hull and be closer than any discrete candidate. This diagnostic never changes queries or selects test samples.',
       'samples':records}
Path(a.output).parent.mkdir(parents=True,exist_ok=True)
write_json_atomic(a.output,value)
print(json.dumps({k:v for k,v in value.items() if k not in ['samples','invalid_sample_ids']}))
