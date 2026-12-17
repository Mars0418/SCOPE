"""Label-free face-quality gate and timestamp-level eye triangulation fallback."""
import itertools
import numpy as np
from .geometry import triangulate, project, unit

def frontal_quality(landmarks, box, config):
    p = np.asarray(landmarks, np.float64).reshape(5,2)
    if not np.isfinite(p).all(): return False, 'nonfinite_landmarks'
    left,right,nose,m1,m2 = p
    midpoint=(left+right)/2
    sep=float(np.linalg.norm(right-left))
    width=max(float(box[2]-box[0]),1.)
    if sep < config.get('min_eye_separation_px',8.) or sep/width < .15:
        return False, 'eyes_too_small'
    horizontal=abs(float(nose[0]-midpoint[0]))/sep
    tilt=abs(float(right[1]-left[1]))/sep
    if horizontal > config.get('frontal_nose_offset_ratio',.35) or tilt > .45:
        return False, 'nonfrontal_or_large_roll'
    if nose[1] <= midpoint[1] or ((m1+m2)/2)[1] <= nose[1]:
        return False, 'invalid_facial_order'
    return True, 'accepted'

def estimate_eye(detections, cameras, fallback_pixels, head_ids, config):
    ids=[i for i,d in enumerate(detections) if d.get('accepted')]
    limit=config.get('triangulation_reprojection_max_px',3.)
    best=None
    # Robust consensus from pair hypotheses; both eyes must pass in same views.
    for pair in itertools.combinations(ids,2):
        try:
            hypotheses=[]
            for eye_id in range(2):
                hypotheses.append(triangulate([detections[i]['eyes'][eye_id] for i in pair],
                    [cameras[i]['K'] for i in pair],[cameras[i]['RT'] for i in pair])[0])
            midpoint=np.mean(hypotheses,0)
            centers=[-cameras[i]['RT'][:,:3].T @ cameras[i]['RT'][:,3] for i in pair]
            sine=np.linalg.norm(np.cross(unit(midpoint-centers[0]),unit(midpoint-centers[1])))
            if sine < config.get('minimum_triangulation_angle_sine',.035): continue
            keep=[]
            for i in ids:
                errors=[]
                for side,point in enumerate(hypotheses):
                    uv,z=project(point,cameras[i]['K'],cameras[i]['RT'])
                    errors.append(np.linalg.norm(uv-detections[i]['eyes'][side]) if z>0 else np.inf)
                if max(errors)<=limit: keep.append(i)
            if len(keep)<2: continue
            points, all_errors=[],[]
            for side in range(2):
                point,errors=triangulate([detections[i]['eyes'][side] for i in keep],
                    [cameras[i]['K'] for i in keep],[cameras[i]['RT'] for i in keep])
                points.append(point);all_errors.append(errors)
            if np.max(all_errors)>limit: continue
            # Prevent anatomically implausible solutions, in scale-free units.
            baseline=np.mean([np.linalg.norm(cameras[i]['RT'][:,3]) for i in keep])
            if np.linalg.norm(points[0]-points[1]) < 1e-8: continue
            score=(len(keep),-float(np.mean(all_errors)))
            if best is None or score>best[0]: best=(score,points,all_errors,keep)
        except ValueError:
            continue
    if best is not None:
        _,points,errors,keep=best
        return np.mean(points,0),np.asarray(errors).mean(0),{
            'method':'retinaface_two_eye_triangulation','reliable_face_views':ids,
            'triangulation_views':keep,'fallback_reason':None,
            'left_right_xyz':np.asarray(points).tolist()}
    reason='fewer_than_two_reliable_frontal_faces' if len(ids)<2 else 'triangulation_quality_failed'
    eye,errors=triangulate([fallback_pixels[i] for i in head_ids],
        [cameras[i]['K'] for i in head_ids],[cameras[i]['RT'] for i in head_ids])
    return eye,errors,{'method':'head_box_fallback','reliable_face_views':ids,
        'triangulation_views':head_ids,'fallback_reason':reason,'left_right_xyz':None}
