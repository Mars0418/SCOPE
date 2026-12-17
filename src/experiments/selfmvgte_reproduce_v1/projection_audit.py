"""Post-hoc projection-convention sensitivity; preserve every frozen endpoint."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from cvgte.preprocess import canonical_camera,undistort_pixel
from experiments.selfmvgte_paper_v2.common import ROOT,atomic,digest
from .loso_inputs import all_rows
from . import loso_protocol as reference


def main(use_main=False):
    if use_main:
        from . import gat_loso_protocol as protocol
    else:protocol=reference
    protocol.verify();base=protocol.OUT
    result=json.loads((base/'report/summary.json').read_text())
    assert result['status']=='complete' and result['completed']==8
    rows={r['sample_id']:r for r in all_rows()}
    gtfile=ROOT/'outputs/mvgt_preprocessed_full_v2/evaluation_only.jsonl'
    truth={r['sample_id']:r for r in map(json.loads,gtfile.read_text().splitlines())}
    runs=[];sources={};extreme=[]
    for seed in [42,43]:
        for fold in ['Commons','Kitchen','Lab','Shop']:
            d=base/fold/f'seed{seed}'
            e=json.loads((d/'evaluation.json').read_text())
            assert e['checkpoint_sha256']==digest(d/'best_loss.pt')
            assert e['protocol_sha256']==digest(base/'protocol.json')
            pred=json.loads((d/'predictions.json').read_text())
            scored=json.loads((d/'scored_predictions.json').read_text())
            sources[f'{fold}_{seed}']={n:digest(d/n) for n in ['evaluation.json','predictions.json','scored_predictions.json']}
            records=[]
            for record in scored:
                sid=record['sample_id'];row=rows[sid]
                gt={v['camera']:v for v in truth[sid]['views']}
                lookup={v['camera']:v for v in record['views']}
                for i,v in enumerate(row['views']):
                    old=lookup[v['camera']];y=gt[v['camera']]
                    assert old['location_valid']==bool(y['distance_2d_valid'])
                    if not old['location_valid']:continue
                    target=np.asarray(y['gaze_xy_px'],float)/[v['width'],v['height']]
                    target_u=undistort_pixel([y['gaze_xy_px']],v,canonical_camera(v,448))[0]/448
                    raw=np.asarray(old['uv'],float)
                    u=np.asarray(pred[sid]['reprojected_uv_undistorted'][i],float)
                    errors=dict(raw_unclipped=float(np.linalg.norm(raw-target)),
                        raw_clipped=float(np.linalg.norm(np.clip(raw,0,1)-target)),
                        undistorted_unclipped=float(np.linalg.norm(u-target_u)),
                        undistorted_clipped=float(np.linalg.norm(np.clip(u,0,1)-target_u)))
                    assert abs(errors['raw_unclipped']-old['distance_2d'])<1e-10
                    records.append(dict(sample_id=sid,camera=v['camera'],head_visible=old['head_visible'],
                        behind_camera=old['camera_z_m']<=0,outside=not ((raw>=0)&(raw<=1)).all(),**errors))
            keys=['raw_unclipped','raw_clipped','undistorted_unclipped','undistorted_clipped']
            values={k:float(np.mean([r[k] for r in records])) for k in keys}
            visible=[r for r in records if r['head_visible']]
            values.update({k+'_head':float(np.mean([r[k] for r in visible])) for k in keys})
            assert abs(values['raw_unclipped']-e['pooled']['distance_2d'])<1e-10
            errors=np.asarray([r['raw_unclipped'] for r in records]);top=max(1,math.ceil(len(errors)*.01))
            runs.append(dict(seed=seed,fold=fold,location_views=len(records),head_visible_views=len(visible),metrics=values,
                raw_quantiles={str(q):float(np.quantile(errors,q)) for q in [.5,.9,.95,.99,1]},
                largest_one_percent_share=float(np.sort(errors)[-top:].sum()/errors.sum()),
                behind_camera_views=sum(r['behind_camera'] for r in records),outside_views=sum(r['outside'] for r in records)))
            extreme.extend(dict(seed=seed,fold=fold,**r) for r in sorted(records,key=lambda r:r['raw_unclipped'],reverse=True)[:10])
    keys=list(runs[0]['metrics']);seeds=[]
    for seed in [42,43]:
        group=[r for r in runs if r['seed']==seed]
        seeds.append(dict(seed=seed,macro={k:float(np.mean([r['metrics'][k] for r in group])) for k in keys}))
    table={k:dict(mean=float(np.mean([r['macro'][k] for r in seeds])),std=float(np.std([r['macro'][k] for r in seeds]))) for k in keys}
    assert abs(table['raw_unclipped']['mean']-result['table']['distance_2d']['mean'])<1e-10
    report=dict(status='complete',scope='Post-hoc projection sensitivity, not checkpoint selection or replacement of primary metrics',
        primary='raw_unclipped',no_prediction_based_exclusion=True,scene_pooling='equal four-scene macro per seed, then two-seed mean/population std',
        source_sha256=digest(__file__),protocol_sha256=digest(base/'protocol.json'),GT_sha256=digest(gtfile),prediction_sources=sources,
        published_definition_uncertainty='Paper does not specify clipping or distortion handling for projected points outside the image; none is silently treated as the author convention.',
        table=table,per_seed=seeds,per_run=runs,largest_errors=extreme,
        unchanged_3d_cm=result['table']['distance_3d_cm'])
    atomic(base/'report/projection_audit.json',report)
    print('PROJECTION_AUDIT',json.dumps(dict(table=table,unchanged_3d_cm=report['unchanged_3d_cm'])),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--main',action='store_true')
    args=p.parse_args();main(args.main)
