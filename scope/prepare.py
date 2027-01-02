"""Build SCOPE inputs from calibrated RGB or RGB-D observations in centimeters."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from torch.nn import functional as F

from .conditioning import fuse_views, head_condition, local_frame, undistort_pixel
from .datasets.gfie import gfie_rows
from .encoders import Encoders, resize_rgb, undistort
from .geometry.candidates import ray_select
from .geometry.multiview import AlignmentError, rasterize_depth, supported, voxel_points
from .geometry.projection import camera_project, sample_maps


def geometry(views, images, K, poses, root, scale, pi, *, offline_alignment=None):
    if all("depth" in v for v in views):
        depths, clouds = [], []
        for v, im, k, pose in zip(views, images, K, poses):
            d = np.load(root / v["depth"], allow_pickle=False).astype("f") * 100
            if d.shape != im.shape[:2]:
                raise ValueError("Use camera-Z in meters aligned to the undistorted RGB image")
            d[~np.isfinite(d) | (d <= 0)] = 0
            depths.append(d)
            stride = 6 if len(views) == 1 else 4
            y, x = np.mgrid[stride // 2 : d.shape[0] : stride, stride // 2 : d.shape[1] : stride]
            good = d[y, x] > 0
            z = d[y[good], x[good]]
            xyz = np.stack(
                [
                    (x[good] + 0.5 - k[0, 2]) / k[0, 0] * z,
                    (y[good] + 0.5 - k[1, 2]) / k[1, 1] * z,
                    z,
                ],
                -1,
            )
            clouds.append(xyz @ pose[:3, :3].T + pose[:3, 3])
        return np.concatenate(clouds).astype("f"), depths
    if pi is None or len(views) < 3 or any("depth" in v for v in views):
        raise ValueError(
            "Supply aligned depths for all views or Pi3X for >= 3 calibrated RGB views"
        )
    from .geometry.reconstruction import reconstruct

    hw = np.array(images[0].shape[:2])
    native = np.stack([resize_rgb(im, v, 448, 336) for im, v in zip(images, views)])
    raster_k = np.diag([448 / hw[1], 448 / hw[0], 1]) @ K
    kn = raster_k.copy()
    kn[:, 1] *= 336 / 448
    kn = kn.astype(np.float32)
    g = reconstruct(pi, native, kn, poses)
    if offline_alignment is not None:
        from .geometry.validation import verify_alignment

        offline_alignment.update(g["alignment"])
        verify_alignment(offline_alignment)
    valid = g["valid"] & np.isfinite(g["points"]).all(-1)
    keep = supported(g["points"], valid, kn, poses)
    cloud = voxel_points(g["points"][keep], scale * 0.002)
    if len(cloud) > 50000:
        cloud = cloud[np.linspace(0, len(cloud) - 1, 50000, dtype=int)]
    raster_k = raster_k.astype(np.float32)
    depths, _ = rasterize_depth(g["points"], valid, raster_k, poses, 448, 448)
    return cloud, depths


def prepare(row, root, encoders, *, offline_alignment=None):
    views = row["views"]
    n = len(views)
    if not 1 <= n <= 6:
        raise ValueError("Expected 1–6 calibrated views")
    images, originals = [], []
    for v in views:
        im = cv2.imread(str(root / v["rgb"]))
        if im is None:
            raise FileNotFoundError(v["rgb"])
        rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        originals.append(rgb)
        v.update(height=im.shape[0], width=im.shape[1])
        if "calibration" in v:
            v["distortion"] = []
            rgb = undistort(
                rgb, np.asarray(v["K"], float), np.array(v["calibration"]["rgb_distortion"])
            )
        elif "distortion" in v and v["distortion"]:
            rgb = undistort(rgb, np.asarray(v["K"], float), np.asarray(v["distortion"], float))
        else:
            v["distortion"] = []
        images.append(rgb)
    if len({im.shape for im in images}) != 1:
        raise ValueError("Use the same RGB dimensions for synchronized cameras")
    if "eye_cm" not in row:
        from .datasets.eyes import relaxed_eye

        detections, intrinsics = [], []
        for image, view in zip(images, views):
            k = np.asarray(view["K"], float)
            intrinsics.append(np.diag([448 / view["width"], 448 / view["height"], 1]) @ k)
            box = view["head_bbox_xyxy"]
            if box is None:
                detections.append({"accepted": False})
                continue
            x, y, u, v = box
            corners = undistort_pixel([[x, y], [x, v], [u, y], [u, v]], view, k)
            crop = np.r_[corners.min(0), corners.max(0)]
            view["undistorted_box"] = crop.tolist()
            detections.append(encoders.eyes.infer(image, crop, {}))
        cache = dict(
            K=np.asarray(intrinsics, np.float32),
            RT=np.asarray([v["RT"] for v in views], np.float32),
            eye_details_json=json.dumps(dict(detections=detections)),
        )
        eye, _ = relaxed_eye(row, cache, {})
    else:
        eye = np.asarray(row["eye_cm"], float)
    K = np.array([v["K"] for v in views], float)
    rt = np.array([v["RT"] for v in views], np.float32)
    poses = np.linalg.inv(np.concatenate([rt, np.tile([0, 0, 0, 1], (n, 1, 1))], 1))
    centers = np.asarray([-pose[:, :3].T @ pose[:, 3] for pose in rt])
    scale = float(np.linalg.norm(centers - eye, axis=1).mean())
    raw, sem = encoders(images, views, 288 if n == 1 else 384, originals)
    head = np.array([v.get("head_bbox_xyxy") is not None for v in views])
    kinect = "calibration" in views[0]
    if n == 1:
        raw = raw.astype(float)
    norms = np.linalg.norm(raw, axis=1)
    if not kinect:
        raw = raw / norms[:, None]
    else:
        # The training pipeline stored normalized boxes and full intrinsics in FP32.
        views = [dict(v, K=np.asarray(v["K"], np.float32).tolist()) for v in views]
        size = np.array([1920, 1080, 1920, 1080])
        for view in views:
            box = view["head_bbox_xyxy"]
            if box is not None:
                view["head_bbox_xyxy"] = ((box / size).astype(np.float32) * size).tolist()
    direction, detail, _ = fuse_views(views, raw, head, rt, eye, norms, row["r0"])
    if "calibration" in views[0]:
        from .datasets.egobody import geometry as kinect_geometry
        from .datasets.egobody import raster_intrinsics

        cloud, depths, full = kinect_geometry(views, root)
    else:
        cloud, depths = geometry(
            views, originals, K, poses, root, scale, encoders.pi, offline_alignment=offline_alignment
        )
        full = cloud
    if not len(cloud):
        raise ValueError("Empty observed surface")
    interval = np.array([0.03 * scale, np.percentile(np.linalg.norm(full - eye, axis=1), 95)], "f")
    pts, _, _ = ray_select(
        cloud, eye, direction, interval, scale, row["sample_id"], row["sigma_deg"]
    )
    if not len(pts):
        raise ValueError("No surface candidates")
    h, w = (252, 448) if n == 1 else ((192, 256) if "depth" in views[0] else (448, 448))
    ih, iw = images[0].shape[:2]
    k = np.tile(np.eye(3, dtype="f"), (6, 1, 1))
    k[:n] = np.diag([w / iw, h / ih, 1]) @ K
    if kinect:
        k = raster_intrinsics(views)
    elif n == 1:
        k[:] = k[0]
    RT = np.tile(np.eye(4, dtype="f")[:3], (6, 1, 1))
    RT[:n] = rt
    RT[n:, 2, 3] = -1e7
    d = np.zeros((6, h, w), "f")
    for j, depth in enumerate(depths):
        d[j] = cv2.resize(depth, (w, h), interpolation=cv2.INTER_NEAREST)
    hw = np.tile(np.array([h, w], "f"), (6, 1))
    uv, _, valid = camera_project(*[torch.from_numpy(a)[None] for a in (pts, k, RT, hw)])
    z = torch.from_numpy(d)
    depth = sample_maps(z[None, :, None], uv).squeeze(-1)
    mask = F.grid_sample(
        (z > 0).float()[:, None],
        (2 * uv - 1).reshape(6, 1, -1, 2),
        mode="nearest",
        align_corners=False,
    ).reshape_as(valid)
    support = (valid & (depth > 0) & (mask > 0.5)).any(1)[0].numpy()
    if not support.any():
        raise ValueError("No valid candidate projections")
    cond = head_condition(dict(views=views), eye.astype("f"), direction, RT, detail)
    if 1 < n < 6:
        cond["local_frame"] = local_frame(direction, rt)
    return dict(
        cond,
        K=k,
        RT=RT,
        image_hw=hw,
        depth_m=d,
        depth_valid=d > 0,
        direction_world=direction.astype("f"),
        scene_scale_m=np.float32(scale),
        semantic=np.pad(sem, ((0, 6 - n), (0, 0), (0, 0), (0, 0))),
        query_xyz_m=pts,
        query_mask=support,
    )


def main(dataset=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    mode = p.add_mutually_exclusive_group(required=dataset is None)
    mode.add_argument("--gfie", choices=["train", "valid", "test"])
    mode.add_argument("--manifest", type=Path)
    p.add_argument("--gat-source", type=Path, required=True)
    p.add_argument("--gat", type=Path, required=True)
    p.add_argument("--omnivore", type=Path)
    p.add_argument("--siglip", default="google/siglip2-so400m-patch16-512")
    p.add_argument("--pi3x", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--limit", type=int)
    p.add_argument("--config", type=Path)
    p.add_argument("--split", choices=["train", "val", "test"])
    p.add_argument("--fold")
    p.add_argument("--builder", type=Path)
    p.add_argument("--retinaface", type=Path)
    a = p.parse_args()
    if dataset == "gfie":
        if not a.gfie and not a.split:
            p.error("Select --split train, val or test")
        a.gfie = a.gfie or ("valid" if a.split == "val" else a.split)
    if dataset in ("mvgt", "egobody"):
        if not a.config or not a.split:
            p.error("Specify --config and --split")
        cfg = yaml.safe_load(a.config.read_text())
        if dataset == "mvgt":
            from .datasets.mvgt import records

            if not a.retinaface or not a.pi3x or a.fold not in cfg["folds"]:
                p.error("MVGT requires --retinaface, --pi3x and --fold")
            rows = records(a.root, a.fold, a.split, cfg["folds"][a.fold])
        else:
            from .datasets.egobody import records

            if not a.builder:
                p.error("Supply EgoBody-10 builder output with --builder")
            rows = records(a.builder, a.split, cfg["folds"]["wearer10"])
    else:
        rows = gfie_rows(a.root, a.gfie) if a.gfie else map(json.loads, a.manifest.open())
    encoders = Encoders(a)
    a.output.mkdir(parents=True, exist_ok=False)
    rejected = 0
    log = a.output / "alignment.jsonl"
    for i, row in enumerate(rows):
        if a.limit is not None and i >= a.limit:
            break
        if dataset == "mvgt":
            alignment = {}
            try:
                x = prepare(row, a.root, encoders, offline_alignment=alignment)
            except AlignmentError as exc:
                with log.open("a") as stream:
                    print(json.dumps(dict(sample_id=row["sample_id"], error=str(exc))), file=stream)
                rejected += 1
                continue
            with log.open("a") as stream:
                record = dict(sample_id=row["sample_id"], alignment=alignment)
                print(json.dumps(record, allow_nan=False), file=stream)
        else:
            x = prepare(row, a.root, encoders)
        np.savez_compressed(a.output / f"{i:07}.npz", **x)
        meta = dict(row.get("labels", {}), sample_id=row["sample_id"])
        (a.output / f"{i:07}.json").write_text(json.dumps(meta, allow_nan=False))
    if rejected:
        raise SystemExit(f"Rejected {rejected} MVGT alignments; see {log}")
