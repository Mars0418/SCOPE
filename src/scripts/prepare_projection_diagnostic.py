#!/usr/bin/env python
"""Evaluation-only projection-consistency diagnostic. Never alters inputs."""
import argparse
import collections
import json
from pathlib import Path
import numpy as np
from cvgte.geometry import project
from cvgte.preprocess import read_jsonl, undistort_pixel, write_json_atomic

p=argparse.ArgumentParser()
p.add_argument('--index',required=True)
p.add_argument('--output',required=True)
a=p.parse_args(); root=Path(a.index)
labels={r['sample_id']:r for r in read_jsonl(root/'evaluation_only.jsonl')}
data=collections.defaultdict(lambda:{'raw':[],'undistorted':[],'raw_to_undistorted':[]})
for row in read_jsonl(root/'inputs.jsonl'):
    annotation=labels[row['sample_id']]
    if not annotation['target_3d']['valid']:continue
    target=np.asarray(annotation['target_3d']['xyz_m'])
    bycamera={v['camera']:v for v in annotation['views']}
    for view in row['views']:
        label=bycamera[view['camera']]
        if label['visibility']!='true' or label['gaze_xy_px'] is None:continue
        raw=np.asarray(label['gaze_xy_px'],np.float64)
        corrected=undistort_pixel([raw],view,np.asarray(view['K']))[0]
        pixel,z=project(target,view['K'],view['RT'])
        if z<=0 or not np.isfinite(pixel).all():continue
        for scene in [row['scene'],'ALL']:
            data[scene]['raw'].append(float(np.linalg.norm(pixel-raw)))
            data[scene]['undistorted'].append(float(np.linalg.norm(pixel-corrected)))
            data[scene]['raw_to_undistorted'].append(float(np.linalg.norm(raw-corrected)))
report={scene:{name:{'count':len(x),'mean_px':float(np.mean(x)),
                    'median_px':float(np.median(x)),'p90_px':float(np.percentile(x,90))}
               for name,x in values.items()} for scene,values in data.items()}
value={'evaluation_only':True,'mask':'official target3D valid and visibility=True',
       'pixel_plane':'original image resolution, K original',
       'does_not_prove_source_rectification':True,'does_not_alter_model_inputs_or_filters':True,
       'release_readme_source_rectification_statement':None,'statistics':report}
Path(a.output).parent.mkdir(parents=True,exist_ok=True)
write_json_atomic(a.output,value)
print(json.dumps(value))
