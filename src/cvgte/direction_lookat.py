"""Look-at (perspective) correction and facing-angle (psi) weighted fusion of per-view GaT gaze.

Input-only: head boxes, calibration, GaT outputs and the input-derived eye. No GT is read here.
Locked a priori on 2026-10-10 (not tuned on any split):
  * GaT frame is relative to the camera->head-crop-centre ray; crop centre = centre of the
    undistorted head box exactly as passed to GaT in preprocess_v2.
  * weight_v = max(cos psi_v, 0) + PSI_FLOOR, psi_v = angle(g_v, camera_centre_v - eye).
"""
import numpy as np
from .preprocess import undistort_pixel

PSI_FLOOR = 0.15
GAT_BASIS = np.diag([-1., -1., 1.])  # same as configs gat_opencv_basis


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def lookat_rotation(ray):
    """Columns x,y,z: z = ray; image 'down' (camera +y) kept as vertical as possible."""
    z = unit(ray)
    up = np.array([0., 1., 0.])
    if abs(z @ up) > .999:
        up = np.array([1., 0., 0.])
    x = unit(np.cross(up, z))
    y = np.cross(z, x)
    return np.stack([x, y, z], 1)


def crop_centre_ray(view):
    """Ray (camera frame, original K) through the centre of the undistorted head box given to GaT."""
    x1, y1, x2, y2 = view['head_bbox_xyxy']
    Korig = np.asarray(view['K'], np.float64)
    corners = np.array([[x1, y1], [x2, y1], [x1, y2], [x2, y2]], float)
    corrected = undistort_pixel(corners, view, Korig)
    cx, cy = (corrected.min(0) + corrected.max(0)) / 2
    return unit(np.linalg.inv(Korig) @ np.array([cx, cy, 1.]))


def angle_deg(a, b):
    return float(np.degrees(np.arccos(np.clip(unit(a) @ unit(b), -1., 1.))))


def fuse(views, camera_directions, head_available, RT, eye, floor=PSI_FLOOR):
    """Return dict with original (equal-weight, uncorrected) and lookat_psi fused world directions."""
    ids = np.flatnonzero(np.asarray(head_available, bool))
    gat = np.asarray(camera_directions, float)
    if len(gat) != len(ids) or not len(ids):
        raise ValueError(f'GaT directions {len(gat)} != head views {len(ids)}')
    RT = np.asarray(RT, float)
    eye = np.asarray(eye, float)
    original, corrected, details = [], [], []
    for j, i in enumerate(ids):
        R, t = RT[i, :, :3], RT[i, :, 3]
        g_model = GAT_BASIS @ unit(gat[j])
        original.append(R.T @ g_model)
        ray = crop_centre_ray(views[i])
        g_world = R.T @ (lookat_rotation(ray) @ g_model)
        centre = -R.T @ t
        psi = angle_deg(g_world, centre - eye)
        weight = max(np.cos(np.radians(psi)), 0.) + floor
        corrected.append(g_world)
        details.append(dict(camera_index=int(i), off_axis_deg=angle_deg(ray, [0, 0, 1]), psi_deg=psi,
                            weight=float(weight), lookat_change_deg=angle_deg(R.T @ g_model, g_world)))
    w = np.array([d['weight'] for d in details])
    return dict(original=unit(np.mean(unit(original), 0)),
                lookat_equal=unit(np.mean(unit(corrected), 0)),
                lookat_psi=unit((w[:, None] * unit(corrected)).sum(0)),
                views=details)
