"""Reclassify cached RetinaFace landmarks; geometry, not frontal appearance, gates eyes."""
import copy
import numpy as np
from .eyes import estimate_eye
from .geometry import triangulate,project

def relaxed_eye(row, cached, config):
    import json
    from .preprocess import undistort_pixel
    detail=json.loads(str(cached["eye_details_json"]))
    detections=copy.deepcopy(detail["detections"])
    cameras=[{"K":cached["K"][i],"RT":cached["RT"][i]} for i in range(6)]
    fallback=[];head_ids=[]
    for i,view in enumerate(row["views"]):
        box=view["head_bbox_xyxy"]
        if box is None:
            fallback.append([np.nan,np.nan])
            detections[i]={"accepted":False,"reason":"no_head_box"}
            continue
        head_ids.append(i)
        x1,y1,x2,y2=box
        fallback.append(undistort_pixel([[x1+.5*(x2-x1),y1+.4*(y2-y1)]],
            view,cached["K"][i])[0])
        d=detections[i]
        d["strict_accepted"]=bool(d.get("accepted"))
        landmarks=d.get("landmarks_full_undistorted")
        reason=None
        if landmarks is None:reason=d.get("reason","no_cached_landmarks")
        else:
            p=np.asarray(landmarks,float)
            if p.shape!=(5,2) or not np.isfinite(p).all():reason="nonfinite_landmarks"
            elif float(d.get("confidence",0))<.9:reason="low_detector_confidence"
            elif np.linalg.norm(p[1]-p[0])<8:reason="eyes_too_small"
            else:
                d["eyes"]=(p[:2]*[448/view["width"],448/view["height"]]).tolist()
        d["accepted"]=reason is None
        d["reason"]=reason or "accepted_geometry_candidate"
    eye,errors,info=estimate_eye(detections,cameras,fallback,head_ids,config)
    if info["method"]=="retinaface_two_eye_triangulation":
        both=np.asarray(info["left_right_xyz"])
        behind=any(project(point,cameras[i]["K"],cameras[i]["RT"])[1]<=0
            for point in both for i in info["triangulation_views"])
        if behind:
            eye,errors=triangulate([fallback[i] for i in head_ids],
                [cameras[i]["K"] for i in head_ids],[cameras[i]["RT"] for i in head_ids])
            info.update(method="head_box_fallback",fallback_reason="refitted_eyes_behind_camera",
                triangulation_views=head_ids,left_right_xyz=None)
    if info.get("fallback_reason")=="fewer_than_two_reliable_frontal_faces":
        info["fallback_reason"]="fewer_than_two_geometry_candidate_faces"
    inliers=info["triangulation_views"] if info["method"]=="retinaface_two_eye_triangulation" else []
    for i,d in enumerate(detections):
        d["accepted_by_geometry"]=i in inliers
        if d.get("accepted") and i not in inliers:
            d["geometry_reason"]="no_consensus_or_triangulation_failed"
    info.update(detections=detections,eye_reprojection_error_px=np.asarray(errors).tolist(),
        detection_candidate_count=sum(bool(d.get("accepted")) for d in detections),
        geometry_inlier_count=len(inliers),
        policy="confidence0.9, head association, finite landmarks, eye separation8px; geometry3px and sine0.035")
    if not np.isfinite(eye).all():raise ValueError("nonfinite_relaxed_eye")
    return np.asarray(eye,np.float32),info
