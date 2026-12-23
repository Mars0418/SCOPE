"""Read GFIE annotations and express world coordinates in centimeters."""

import csv

import numpy as np


def gfie_rows(root, split):
    fx, fy, cx, cy = map(float, np.load(root / "CameraKinect.npy"))
    with (root / f"{split}_annotation.txt").open() as stream:
        for r in csv.DictReader(stream):
            sid = f"{split}/scene{int(r['scene_id'])}/{int(r['frame_id']):04d}"
            view = dict(
                rgb=f"rgb/{sid}.jpg",
                depth=f"depth/{sid}.npy",
                K=[[fx, 0, cx], [0, fy, cy], [0, 0, 1]],
                RT=np.eye(4)[:3].tolist(),
                head_bbox_xyxy=[int(r[k]) for k in ("h_x_min", "h_y_min", "h_x_max", "h_y_max")],
            )
            yield dict(
                sample_id=sid,
                eye_cm=[100 * float(r["eye_" + k]) for k in "XYZ"],
                views=[view],
                r0=3.255826234817505,
                sigma_deg=28.78855633683283,
                labels=dict(
                    gaze_uv=[float(r["gaze_u"]) / 1920, float(r["gaze_v"]) / 1080],
                    target_xyz=[100 * float(r["gaze_" + k]) for k in "XYZ"],
                    common_localization=0 <= float(r["gaze_u"]) <= 1920
                    and 0 <= float(r["gaze_v"]) <= 1080,
                ),
            )
