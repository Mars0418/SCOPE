"""Undistorted EgoBody Kinect RGB views in the same pixel frame as views[cam].*.uv_undistorted_px
(cv2.undistort with newCameraMatrix = rgb_K). check_frame() asserts the eye projection matches the label."""
import numpy as np, cv2
from protocol import ROOT
from experiments.egobody_storage_v1.dataset import calibration
DATA = ROOT / 'data/egobody_surface_official_v1'

def cam(recording, c):
    x = calibration(recording)['cameras'][c]
    K = np.asarray(x['rgb_K'], float); dist = np.asarray(x['rgb_distortion'], float).ravel()
    T = np.asarray(x['rgb_to_master'], float)   # camera -> master
    return K, dist, T

def undistorted(row, c):
    K, dist, _ = cam(row['recording'], c)
    img = cv2.imread(str(DATA / 'raw' / row['exo_rgb_members'][c]))
    if img is None: raise FileNotFoundError(row['exo_rgb_members'][c])
    return cv2.undistort(img, K, dist, None, K)

def check_frame(row, tol_px=1.0):
    E = np.asarray(row['eye_device_master_m'], float)
    for c, v in row['views'].items():
        K, _, T = cam(row['recording'], c)
        p = np.linalg.inv(T) @ np.r_[E, 1.]; uv = (K @ p[:3])[:2] / p[2]
        ref = np.asarray(v['eye']['uv_undistorted_px'], float)
        assert np.abs(uv - ref).max() < tol_px, (row['sample_id'], c, uv, ref)
