"""Post-freeze MVGT teacher benchmark, never used for model selection.

Requires the main-method protocol and GPU preflight to be fixed before reading
any MVGT gaze labels. This preserves the already-decided training recipe.
"""
import json
from pathlib import Path

import cv2
import numpy as np

from experiments.selfmvgte_paper_v2.common import ROOT,atomic,digest
from cvgte.preprocess import canonical_camera,undistort_pixel
from .loso_inputs import all_rows
from .metrics import ap
from .gat_loso_protocol import OUT as MAIN,verify

OUT=MAIN/'teacher_benchmark'


def main():
    verify()
    preflight=json.loads((MAIN/'preflight.json').read_text())
    assert preflight['status']=='passed' and preflight['protocol_sha256']==digest(MAIN/'protocol.json')
    binding=json.loads((MAIN/'teacher_binding.json').read_text())
    pseudo={r['sample_id']:r for r in map(json.loads,(MAIN/'teacher/pseudo.jsonl').read_text().splitlines())}
    gtpath=ROOT/'outputs/mvgt_preprocessed_full_v2/evaluation_only.jsonl'
    gt={r['sample_id']:r for r in map(json.loads,gtpath.read_text().splitlines())}
    records=[]
    for row in all_rows():
        sid=row['sample_id']
        label=pseudo[sid]
        uv=np.asarray(label['pseudo_uv'],float);prob=np.asarray(label['pseudo_inout'],float)
        head=np.asarray(label['pseudo_inout_valid'],bool)
        truth={v['camera']:v for v in gt[sid]['views']}
        for i,v in enumerate(row['views']):
            if not head[i]:continue
            assert v['head_bbox_xyxy'] is not None
            y=truth[v['camera']]
            camera=np.linalg.inv(canonical_camera(v,448))@np.r_[uv[i]*448,1.]
            pixel,_=cv2.projectPoints(camera.reshape(1,1,3),np.zeros(3),np.zeros(3),
                np.asarray(v['K'],float),np.asarray(v['distortion'],float))
            raw_uv=pixel.reshape(2)/[v['width'],v['height']]
            raw_error=canonical_error=None
            if y['distance_2d_valid']:
                target=np.asarray(y['gaze_xy_px'],float)/[v['width'],v['height']]
                raw_error=float(np.linalg.norm(raw_uv-target))
                target_canonical=undistort_pixel([y['gaze_xy_px']],v,canonical_camera(v,448))[0]/448
                canonical_error=float(np.linalg.norm(uv[i]-target_canonical))
            records.append(dict(sample_id=sid,scene=row['scene'],camera=v['camera'],raw_2d=raw_error,
                undistorted_2d=canonical_error,probability=float(prob[i]),inside=bool(y['in_frame_label']),
                inout_valid=y['in_frame_label'] is not None))
    def score(rs):
        loc=[r for r in rs if r['raw_2d'] is not None];io=[r for r in rs if r['inout_valid']]
        return dict(head_visible_views=len(rs),location_views=len(loc),inout_views=len(io),
            raw_2d=float(np.mean([r['raw_2d'] for r in loc])),undistorted_2d=float(np.mean([r['undistorted_2d'] for r in loc])),
            ap=ap([r['inside'] for r in io],[r['probability'] for r in io]))
    scenes={s:score([r for r in records if r['scene']==s]) for s in sorted({r['scene'] for r in records})}
    result=dict(status='complete',source_sha256=digest(__file__),GT_sha256=digest(gtpath),
        teacher_checkpoint_sha256=binding['checkpoint_sha256'],pseudo_sha256=binding['pseudo_sha256'],
        main_protocol_sha256=digest(MAIN/'protocol.json'),per_scene=scenes,
        macro={k:float(np.mean([v[k] for v in scenes.values()])) for k in ['raw_2d','undistorted_2d','ap']},pooled=score(records),
        paper_reference=dict(head_visible_2d=.165,head_visible_ap=.890),
        note='Source-selected GaT-token teacher and 3D training protocol frozen before this MVGT benchmark; no tuning or checkpoint selection. This is a teacher-only benchmark, not the final six Self-MVGTE endpoints.')
    atomic(OUT/'summary.json',result);atomic(OUT/'records.json',records)
    print('GAT_TEACHER_BENCHMARK',json.dumps(result),flush=True)


if __name__=='__main__':main()
