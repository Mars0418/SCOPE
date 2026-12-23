"""EgoBody-10 builder outputs, Kinect depth rasterization and proxy head boxes."""

import json
from functools import lru_cache

import cv2
import numpy as np


def projection(point, pose, intrinsic, distortion):
    xyz = pose[:3, :3] @ point + pose[:3, 3]
    if xyz[2] <= 0:
        return None, False, xyz[2]
    uv = (intrinsic @ xyz)[:2] / xyz[2]
    raw, _ = cv2.projectPoints(xyz, np.zeros(3), np.zeros(3), intrinsic, distortion)
    inside = all(0 <= x < 1920 and 0 <= y < 1080 for x, y in (uv, raw.ravel()))
    return uv, inside, xyz[2]


def proxy_box(eye, pose, intrinsic, distortion):
    uv, inside, z = projection(eye, pose, intrinsic, distortion)
    if not inside:
        return None
    size = intrinsic.diagonal()[:2] * 0.375 / z
    return np.r_[uv - size * [0.5, 0.4], uv + size * [0.5, 0.6]].tolist()


def records(builder, split, config):
    paths = sorted((builder / split).glob("*.jsonl"))
    if not paths:
        raise FileNotFoundError(f"No EgoBody-10 builder outputs under {builder / split}")
    for path in paths:
        cal = json.loads(path.with_suffix(".json").read_text())
        with path.open() as stream:
            for row in map(json.loads, stream):
                eye, target = np.array(row["eye_master_m"]), np.array(row["target_xyz_m"])
                views, evaluation = [], []
                for name, image in sorted(row["exo_rgb_members"].items()):
                    cam = cal[name]
                    pose = np.linalg.inv(np.array(cam["rgb_to_master"], float))
                    k, dist = np.array(cam["rgb_K"], float), np.array(cam["rgb_distortion"], float)
                    box = proxy_box(eye, pose, k, dist)
                    if box is not None:
                        box = np.clip(box, 0, [1920, 1080, 1920, 1080]).tolist()
                    uv, visible, _ = projection(target, pose, k, dist)
                    # The sensor transform is stored in FP32 meters before conversion.
                    pose = pose.astype(np.float32)
                    pose[:3, 3] *= 100
                    camera = dict(K=k.tolist(), RT=pose[:3].tolist())
                    views.append(
                        dict(
                            **camera,
                            rgb=image,
                            depth=row["exo_depth_members"][name],
                            calibration=cam,
                            head_bbox_xyxy=box,
                        )
                    )
                    evaluation.append(
                        dict(
                            **camera,
                            name=name,
                            image_wh=[1920, 1080],
                            target_uv=None if uv is None else (uv / [1920, 1080]).tolist(),
                            visible=visible,
                            inout=int(visible),
                        )
                    )
                labels = dict(
                    target_xyz=(target * 100).tolist(),
                    eval_views=evaluation,
                    inout=[v["inout"] for v in evaluation] + [0] * (6 - len(views)),
                    inout_valid=[i < len(views) for i in range(6)],
                )
                yield dict(
                    sample_id=row["sample_id"],
                    eye_cm=(eye * 100).tolist(),
                    labels=labels,
                    views=views,
                    r0=config["r0"],
                    sigma_deg=config["sigma_deg"],
                )


@lru_cache(maxsize=8)
def depth_rays(intrinsics, distortion, height, width):
    y, x = np.mgrid[:height, :width]
    pixels = np.stack([x, y], -1).reshape(-1, 1, 2).astype(float)
    xy = cv2.undistortPoints(pixels, np.array(intrinsics).reshape(3, 3), np.array(distortion))
    return np.c_[xy.reshape(-1, 2), np.ones(height * width)].reshape(height, width, 3)


def raster_intrinsics(views):
    # Scale all six slots in FP32, including unused camera slots.
    k = np.tile(np.eye(3, dtype=np.float32), (6, 1, 1))
    k[: len(views)] = [view["K"] for view in views]
    k[:, 0] *= np.float32(256 / 1920)
    k[:, 1] *= np.float32(192 / 1080)
    return k


def geometry(views, root):
    full, sampled = [], []
    for view in views:
        cam = view["calibration"]
        raw = cv2.imread(str(root / view["depth"]), cv2.IMREAD_UNCHANGED)
        if raw is None or raw.dtype != np.uint16 or raw.ndim != 2:
            raise ValueError(f"Expected a uint16 Kinect depth map at {view['depth']}")
        depth = raw.astype("f") * 0.000125
        rays = depth_rays(
            tuple(np.ravel(cam["depth_K"])), tuple(np.ravel(cam["depth_distortion"])), *depth.shape
        )
        pose = np.array(cam["depth_to_master"])
        xyz = rays * depth[..., None]
        good = (depth >= 0.1) & (depth <= 8.0)
        full.append(xyz[good] @ pose[:3, :3].T + pose[:3, 3])
        sub = xyz[::4, ::4][good[::4, ::4]]
        sampled.append(sub @ pose[:3, :3].T + pose[:3, 3])
    cloud = (np.concatenate(full) * 100).astype("f")
    depths = []
    for view, raster_k in zip(views, raster_intrinsics(views)):
        pose = np.asarray(view["RT"], "f")
        k = np.diag([256 / 1920, 192 / 1080, 1.0]) @ view["K"]
        cam = cloud @ pose[:, :3].T + pose[:, 3]
        z = cam[:, 2]
        with np.errstate(invalid="ignore", divide="ignore"):
            uv = (cam @ raster_k.T)[:, :2] / z[:, None]
        valid = (z > 0) & (uv >= 0).all(1) & (uv < [256, 192]).all(1)
        x, y = uv[valid].astype(int).T
        raster = np.full((192, 256), np.inf, "f")
        np.minimum.at(raster, (y, x), z[valid])
        dist = np.array(view["calibration"]["rgb_distortion"])
        mx, my = cv2.initUndistortRectifyMap(k, dist, None, k, (256, 192), cv2.CV_32FC1)
        support = (mx >= 0) & (mx < 255) & (my >= 0) & (my < 191)
        depths.append(np.where(support & np.isfinite(raster), raster, 0))
    return (np.concatenate(sampled) * 100).astype("f"), depths, cloud
