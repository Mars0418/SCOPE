"""Six Table-1 endpoints, with explicit coordinates, denominators and pooling.

Evaluate only after the model/checkpoint is frozen. Never silently drop a
prediction because its error is large, outside the image, or behind a camera.
"""
import math
import numpy as np

TARGETS = dict(distance_3d_cm=74.09, distance_2d=.108, inout_ap=.910,
               angular_error_degrees=13.08, distance_2d_head_visible=.093, inout_ap_head_visible=.929)


def ap(truth, score):
    truth, score = np.asarray(truth, bool), np.asarray(score, float)
    assert truth.shape == score.shape and np.isfinite(score).all()
    if not truth.any():
        return None
    order = np.argsort(-score, kind='stable')
    truth, score = truth[order], score[order]
    end = np.r_[np.flatnonzero(np.diff(score) != 0), len(score)-1]
    tp = truth.cumsum()[end]
    return float(np.sum(np.diff(np.r_[0., tp/truth.sum()]) * tp/(end+1)))


def angle(a,b):
    a,b = np.asarray(a,float),np.asarray(b,float)
    den = np.linalg.norm(a)*np.linalg.norm(b)
    if den <= 1e-12:
        raise ValueError('Degenerate predicted or true direction; do not silently exclude')
    return float(np.degrees(np.arccos(np.clip(a@b/den,-1,1))))


def mean(values):
    return float(np.mean(values)) if values else None


def aggregate(records):
    """Records contain one prediction per sample, six nested view predictions."""
    d3 = [r['distance_3d_cm'] for r in records if r['distance_3d_cm'] is not None]
    angular = [r['angular_error_degrees'] for r in records if r['angular_error_degrees'] is not None]
    common_eye = [r['angle_common_gt_eye_degrees'] for r in records if r['angle_common_gt_eye_degrees'] is not None]
    views = [v for r in records for v in r['views']]
    loc = [v for v in views if v['location_valid']]
    loc_head = [v for v in loc if v['head_visible']]
    io = [v for v in views if v['inout_valid']]
    io_head = [v for v in io if v['head_visible']]
    return dict(samples=len(records), distance_3d_cm=mean(d3), angular_error_degrees=mean(angular),
        angle_common_gt_eye_degrees=mean(common_eye), distance_2d=mean([v['distance_2d'] for v in loc]),
        distance_2d_head_visible=mean([v['distance_2d'] for v in loc_head]),
        inout_ap=ap([v['inside'] for v in io],[v['probability'] for v in io]),
        inout_ap_head_visible=ap([v['inside'] for v in io_head],[v['probability'] for v in io_head]),
        counts=dict(distance_3d=len(d3), angle=len(angular), distance_2d=len(loc), distance_2d_head_visible=len(loc_head),
            inout=len(io), inout_head_visible=len(io_head)),
        diagnostics=dict(behind_camera_views=sum(v['camera_z_m']<=0 for v in views),
            out_of_image_views=sum(not (np.asarray(v['uv'])>=0).all() or not (np.asarray(v['uv'])<=1).all() for v in views)))


def evaluate(rows, predictions, labels):
    """Predictions use metres; released MVGT calibration and 3D labels use cm.

    2D predictions are distorted back to the ORIGINAL annotation image plane.
    Angular error compares (pred_target - estimated_eye) to the released GT
    (target - GT_eye); the shared GT-eye definition is an additional diagnostic.
    labels is the evaluation-only mapping, never a training dataset input.
    """
    import cv2
    assert set(predictions) == {r['sample_id'] for r in rows}
    result = []
    for row in rows:
        sid = row['sample_id']; pred = predictions[sid]; gt = labels[sid]
        xyz = np.asarray(pred['gaze_xyz_m'],float); eye = np.asarray(pred['estimated_eye_xyz_m'],float)
        prob = np.asarray(pred['inout_probability'],float)
        assert xyz.shape == eye.shape == (3,) and prob.shape == (6,)
        assert np.isfinite(xyz).all() and np.isfinite(eye).all() and np.isfinite(prob).all()
        assert ((prob>=0)&(prob<=1)).all()
        def point(key):
            p = gt[key]
            return np.asarray(p['xyz_m'],float)*.01 if p['valid'] else None
        target, gt_eye = point('target_3d'), point('eye_3d')
        rec = dict(sample_id=sid, scene=row['scene'],
            distance_3d_cm=float(np.linalg.norm(xyz-target)*100) if target is not None else None,
            angular_error_degrees=angle(xyz-eye,target-gt_eye) if target is not None and gt_eye is not None else None,
            angle_common_gt_eye_degrees=angle(xyz-gt_eye,target-gt_eye) if target is not None and gt_eye is not None else None, views=[])
        view_gt = {v['camera']:v for v in gt['views']}
        for i,v in enumerate(row['views']):
            y = view_gt[v['camera']]
            rt = np.asarray(v['RT'],float); rt[:,3] *= .01
            k = np.asarray(v['K'],float)
            rvec,_ = cv2.Rodrigues(rt[:,:3])
            pixel,_ = cv2.projectPoints(xyz.reshape(1,1,3),rvec,rt[:,3],k,np.asarray(v['distortion'],float))
            uv = pixel.reshape(2)/[v['width'],v['height']]
            assert np.isfinite(uv).all(), ('nonfinite_projection',sid,v['camera'])
            use = bool(y['distance_2d_valid'])
            target_uv = np.asarray(y['gaze_xy_px'],float)/[v['width'],v['height']] if use else None
            rec['views'].append(dict(camera=v['camera'],uv=uv.tolist(),probability=float(prob[i]),
                camera_z_m=float(rt[2,:3]@xyz+rt[2,3]),head_visible=v['head_bbox_xyxy'] is not None,
                location_valid=use,distance_2d=float(np.linalg.norm(uv-target_uv)) if use else None,
                inside=bool(y['in_frame_label']),inout_valid=y['in_frame_label'] is not None))
        result.append(rec)
    per_scene = {scene:aggregate([r for r in result if r['scene']==scene]) for scene in sorted({r['scene'] for r in result})}
    macro = {k:mean([v[k] for v in per_scene.values()]) for k in TARGETS}
    return dict(per_scene=per_scene, macro=macro, pooled=aggregate(result), predictions=result,
        metric_notes=dict(two_d='original distorted annotation image plane, L2 of coordinates normalized separately by width/height',
            angular_primary='predicted direction uses estimated eye; GT direction uses released GT eye',
            angular_alternative='both directions originate at GT eye, reported separately',
            masks='target visibility true for 2D; true and occlusion positive for AP; released valid3D error<=35px',
            selection='GT metrics evaluation only; not checkpoint selection'))


def self_check():
    from sklearn.metrics import average_precision_score
    for y,p in [([0,1,1,0],[.1,.8,.8,.8]),([1,0],[.5,.5]),([0,1],[.9,.1])]:
        assert abs(ap(y,p)-average_precision_score(y,p))<1e-12
    assert abs(angle([1,0,0],[0,1,0])-90)<1e-12
    assert abs(angle([1,1,0],[20,20,0]))<1e-5
    # Independent exact geometry: known identity camera, unit-focal camera and
    # a target 1 m in front, raw released calibration/GT in centimetres.
    v=dict(camera='Cam1',K=[[100,0,50],[0,100,50],[0,0,1]],RT=[[1,0,0,0],[0,1,0,0],[0,0,1,0]],
        distortion=[0,0,0,0,0],width=100,height=100,head_bbox_xyxy=[1,1,10,10])
    row=dict(sample_id='s',scene='X',views=[dict(v,camera=f'Cam{i+1}') for i in range(6)])
    lab=dict(target_3d=dict(valid=True,xyz_m=[0,0,100]),eye_3d=dict(valid=True,xyz_m=[0,0,0]),
        views=[dict(camera=f'Cam{i+1}',distance_2d_valid=True,gaze_xy_px=[50,50],in_frame_label=True) for i in range(6)])
    pred=dict(gaze_xyz_m=[0,0,1],estimated_eye_xyz_m=[0,0,0],inout_probability=[1]*6)
    a=evaluate([row],{'s':pred},{'s':lab})
    assert a['pooled']['distance_3d_cm']==0 and a['pooled']['distance_2d']==0
    assert a['pooled']['angular_error_degrees']==0 and a['pooled']['inout_ap']==1
    assert a['pooled']['counts']['distance_2d']==6
    print('METRIC_SELF_CHECK_PASSED')


if __name__=='__main__':
    self_check()
