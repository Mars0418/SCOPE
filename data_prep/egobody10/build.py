"""Reconstruct EgoBody-10 locally from the extracted EgoBody archives."""

import argparse
import csv
import ctypes
import gzip
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
CAMERAS = ["master", "sub_1", "sub_2", "sub_3", "sub_4"]


def key(value):
    return hashlib.sha256(value.encode()).hexdigest()[:24]


def read(path):
    return json.loads(path.read_text())


def load_mesh():
    fn = ctypes.CDLL(str(HERE / "mesh.so")).intersect_depth_mesh
    doubles = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    fn.argtypes = [
        np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS"),
        np.ctypeslib.ndpointer(np.uint8, flags="C_CONTIGUOUS"),
        ctypes.c_int,
        ctypes.c_int,
        doubles,
        doubles,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        doubles,
    ]
    fn.restype = ctypes.c_int64
    return fn


def cameras(root, transforms, names):
    result = {}
    for name, serial in zip(CAMERAS, [12, 11, 13, 14, 15]):
        if name not in names:
            continue
        folder = root / "kinect_cam_params" / ("kinect_" + name)
        ir = read(folder / "IR.json")
        rgb = read(folder / "Color.json")
        pose = np.eye(4)
        if name != "master":
            pose = np.array(read(transforms / f"kinect_{serial}to12_color.json")["trans"])
        result[name] = dict(
            rgb_K=rgb["camera_mtx"],
            rgb_distortion=rgb["k"],
            depth_K=ir["camera_mtx"],
            depth_distortion=ir["k"],
            rgb_to_master=pose.tolist(),
            depth_to_master=(pose @ ir["ext_depth2color"]).tolist(),
        )
    return result


def gaze_rows(root, recording, transform, wanted):
    paths = list((root / "egocentric_gaze" / recording).rglob("*_head_hand_eye.csv"))
    if len(paths) != 1:
        raise ValueError(f"Expected one gaze CSV for {recording}, found {len(paths)}")
    rows = {}
    with paths[0].open(encoding="utf-8-sig") as stream:
        for row in csv.reader(stream):
            tag = key(f"{recording}:{int(row[0])}")
            if tag not in wanted:
                continue
            head = np.array(row[1:17], float).reshape(4, 4)
            eye = transform[:3, :3] @ head[:3, 3] + transform[:3, 3]
            direction = np.array(row[856:859], float)
            ray = transform[:3, :3] @ (direction / np.linalg.norm(direction))
            ray /= np.linalg.norm(ray)
            if tag in rows and not np.allclose(rows[tag], [eye, ray]):
                raise ValueError(f"Ambiguous gaze timestamp in {recording}")
            rows[tag] = (eye, ray)
    if wanted - rows.keys():
        raise ValueError(f"Missing {len(wanted - rows.keys())} gaze records in {recording}")
    return rows


def intersect(fn, path, calibration, eye, ray, cache, camera):
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None or image.ndim != 2 or image.dtype != np.uint16:
        raise ValueError(f"Expected uint16 depth at {path}")
    h, w = image.shape
    if (camera, h, w) not in cache:
        y, x = np.mgrid[:h, :w]
        pixels = np.stack([x, y], -1).astype(float).reshape(-1, 1, 2)
        xy = cv2.undistortPoints(
            pixels,
            np.array(calibration["depth_K"], float),
            np.array(calibration["depth_distortion"], float),
        )
        cache[camera, h, w] = np.c_[xy.reshape(-1, 2), np.ones(h * w)]
    depth = image.astype(np.float32) * 0.000125
    points = cache[camera, h, w] * depth.reshape(-1, 1)
    pose = np.array(calibration["depth_to_master"])
    world = np.ascontiguousarray(points @ pose[:3, :3].T + pose[:3, 3], np.float32)
    valid = np.ascontiguousarray((depth >= 0.1) & (depth <= 8), np.uint8)
    distance = np.empty(1, np.float64)
    fn(world, valid, h, w, eye, ray, 1, 0.05, 0.1, 8.0, distance)
    return distance[0]


def selected(mask):
    return [name for i, name in enumerate(CAMERAS) if mask & (1 << i)]


def build(root, output, recording, group, fn):
    frames = group["frames"]
    transforms = root / "calibrations" / recording / "cal_trans"
    transform = np.array(read(transforms / "holo_to_kinect12.json")["trans"], float)
    gaze = gaze_rows(root, recording, transform, {tag for _, tag, _ in frames})
    names = {c for _, _, mask in frames for c in selected(mask)}
    calibration = cameras(root, transforms, names)
    folder = output / group["split"]
    folder.mkdir(exist_ok=True, parents=True)
    cache = {}
    path = folder / (recording + ".jsonl")
    temporary = path.with_suffix(".partial")
    with temporary.open("w") as stream:
        for frame, tag, mask in frames:
            eye, ray = gaze[tag]
            rgb, depth, hits = {}, {}, []
            for camera in selected(mask):
                stem = f"{recording}/{camera}/frame_{frame:05d}"
                rgb[camera] = f"kinect_color/{stem}.jpg"
                depth[camera] = f"kinect_depth/{stem}.png"
                if not (root / rgb[camera]).is_file():
                    raise FileNotFoundError(rgb[camera])
                hits.append(
                    intersect(
                        fn, root / depth[camera], calibration[camera], eye, ray, cache, camera
                    )
                )
            distance = min(hits)
            if not np.isfinite(distance):
                raise ValueError(f"No surface hit at {recording} frame {frame}")
            row = dict(
                sample_id=f"EgoBody:{recording}:{frame}",
                recording=recording,
                frame=frame,
                split=group["split"],
                eye_master_m=eye.tolist(),
                ray_unit_master=ray.tolist(),
                target_xyz_m=(eye + distance * ray).tolist(),
                exo_rgb_members=rgb,
                exo_depth_members=depth,
            )
            print(json.dumps(row, allow_nan=False), file=stream)
    path.with_suffix(".json").write_text(json.dumps(calibration, indent=2))
    temporary.replace(path)
    print(recording, group["split"], len(frames), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--recording", help="Build a single recording by directory name")
    args = parser.parse_args()
    with gzip.open(HERE / "selection.json.gz", "rt") as stream:
        index = json.load(stream)
    available = {key(p.name): p.name for p in (args.root / "kinect_color").iterdir() if p.is_dir()}
    if args.recording:
        code = key(args.recording)
        if code not in index:
            parser.error("Recording outside the EgoBody-10 selection")
        index = {code: index[code]}
    missing = index.keys() - available.keys()
    if missing:
        parser.error(f"Missing {len(missing)} selected recordings under kinect_color")
    fn = load_mesh()
    for code, group in index.items():
        build(args.root, args.output, available[code], group, fn)


if __name__ == "__main__":
    main()
