"""Current EgoBody device-eye inputs, separate surface labels, and true-inverse cameras.

Only exocentric RGB, official Color calibration and the supplied device position
enter input rows. Ground-truth rays, targets, measured depth, and recorded ranges
are never exposed to extraction/model inputs. Raw ZIPs are read in place.
"""
from __future__ import annotations
import gzip
import importlib.util
import json
from functools import lru_cache
from pathlib import Path
import numpy as np
from .common import ROOT, MANIFEST

SLOTS = ("master", "sub_1", "sub_2", "sub_3", "sub_4")
SPLITS = ("train", "val", "test")
EXTRINSICS = {"sub_1": "kinect_11to12_color.json", "sub_2": "kinect_13to12_color.json",
              "sub_3": "kinect_14to12_color.json", "sub_4": "kinect_15to12_color.json"}
EXPECTED_COUNTS = {"train": 63065, "val": 14731, "test": 46961}
EYE_SOURCE = "hololens_head_pose_translation"
TARGET_SOURCE = "device_ray_synchronized_measured_Kinect_surface"
GT_INDEX = ROOT / "outputs/egobody_full_gt_20261021"
ARCHIVES = ROOT / "data/egobody_full/archives"
INPUT_KEYS = frozenset({"sample_id", "recording", "scene", "room", "frame", "split",
                       "eye_device_master_m", "exo_rgb_members", "views"})
VIEW_KEYS = frozenset({"camera", "slot", "K", "RT", "distortion", "width", "height", "rgb_entry"})


def _rows(split):
    if split not in SPLITS:
        raise ValueError("Unknown official split: " + str(split))
    with (MANIFEST / (split + ".jsonl")).open() as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("split") != split or row.get("source_official_split") != split:
                raise ValueError("Official split mismatch")
            yield row


def _official_contract(row):
    sid = row["sample_id"]
    if sid != f"EgoBody:{row['recording']}:{int(row['frame'])}":
        raise ValueError("Sample identity mismatch: " + sid)
    if row.get("coordinate_frame") != "master_Kinect_RGB" or row.get("unit") != "m":
        raise ValueError("Wrong coordinate frame or units: " + sid)
    if row.get("eye_source") != EYE_SOURCE or row.get("gaze_gt_source") != TARGET_SOURCE:
        raise ValueError("Wrong eye/target provenance: " + sid)
    if row["eye_device_master_m"] != row["eye_master_m"] or row["target_xyz_m"] != row["gaze_gt_master_m"]:
        raise ValueError("Aliases disagree: " + sid)
    e, t, d = (np.asarray(row[k], dtype=np.float64) for k in
               ("eye_device_master_m", "target_xyz_m", "ray_unit_master"))
    if any(x.shape != (3,) or not np.isfinite(x).all() for x in (e, t, d)):
        raise ValueError("Nonfinite or malformed geometry: " + sid)
    distance = float(row["recovered_distance_m"])
    if (not np.isfinite(distance) or distance <= 0 or abs(np.linalg.norm(d) - 1) > 1e-7
            or np.linalg.norm(t - e - distance * d) > 1e-7):
        raise ValueError("Surface target does not match device-eye ray: " + sid)
    if row.get("target_valid") is not True or row.get("noise") != "none":
        raise ValueError("Wrong validity/noise convention: " + sid)
    if row["room"] == "seminar_h52" or sid == "EgoBody:recording_20211004_S19_S06_01:2323":
        raise ValueError("Excluded sample present: " + sid)


@lru_cache(maxsize=2)
def _index(recording):
    if Path(recording).name != recording:
        raise ValueError("Unsafe recording name")
    with gzip.open(GT_INDEX / "index" / (recording + ".json.gz"), "rt") as stream:
        value = json.load(stream)
    if value["info"]["recording_name"] != recording:
        raise ValueError("Index recording mismatch")
    return value


@lru_cache(maxsize=1)
def _camera_parameters():
    return json.loads((GT_INDEX / "camera_parameters.json").read_text())


def _transform(value):
    value = np.asarray(value, dtype=np.float64)
    if value.shape != (4, 4) or not np.isfinite(value).all() or not np.allclose(value[3], [0, 0, 0, 1], atol=1e-8):
        raise ValueError("Invalid official calibration matrix")
    rotation = value[:3, :3]
    # Official Color rotations are slightly nonorthogonal. Do not replace the
    # supplied matrix by an SVD fit or use transpose as its inverse.
    if np.max(np.abs(rotation @ rotation.T - np.eye(3))) > .005 or abs(np.linalg.det(rotation) - 1) > .005:
        raise ValueError("Official calibration outside audited numerical tolerance")
    return value


@lru_cache(maxsize=128)
def _cameras(recording):
    calibration = _index(recording)["calibration"]
    parameters = _camera_parameters()
    result = {}
    for slot, camera in enumerate(SLOTS):
        if camera == "master":
            to_master = np.eye(4)
        else:
            key = "cal_trans/" + EXTRINSICS[camera]
            if key not in calibration:
                continue
            to_master = _transform(calibration[key]["trans"])
        color = parameters[f"kinect_cam_params/kinect_{camera}/Color.json"]
        k = np.asarray(color["camera_mtx"], dtype=np.float64)
        distortion = np.asarray(color["k"], dtype=np.float64).reshape(-1)
        if k.shape != (3, 3) or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0 or not np.isfinite(distortion).all():
            raise ValueError("Invalid Color camera parameters")
        inverse = np.linalg.inv(to_master)
        if not np.allclose(inverse @ to_master, np.eye(4), rtol=0, atol=1e-10):
            raise ValueError("Camera inverse check failed")
        result[camera] = dict(camera=camera, slot=slot, K=k.tolist(), RT=inverse[:3].tolist(),
                              distortion=distortion.tolist())
    return result


def camera_mapping(recording=None):
    """Fresh official Color cameras; RT maps master RGB meters to camera RGB."""
    if recording is not None:
        return _cameras(recording)
    names = sorted({r["recording"] for r in load_inputs()})
    return {name: _cameras(name) for name in names}


def _input(row):
    _official_contract(row)
    index = _index(row["recording"])
    if index["split"] != row["split"]:
        raise ValueError("Source index disagrees with official split")
    rgb = index["rgb"][str(row["frame"])]
    cameras = _cameras(row["recording"])
    views = []
    for camera in SLOTS:
        if camera not in row["exo_rgb_members"]:
            continue
        if camera not in cameras or camera not in rgb:
            raise ValueError("Missing calibrated RGB view")
        entry = rgb[camera]
        if len(entry) != 6 or entry[-1] != row["exo_rgb_members"][camera]:
            raise ValueError("Original ZIP member/index mismatch")
        expected = f"kinect_color/{row['recording']}/{camera}/frame_{row['frame']:05d}.jpg"
        if entry[-1] != expected:
            raise ValueError("Unexpected RGB member identity")
        views.append(dict(cameras[camera], width=0, height=0, rgb_entry=entry))
    if len(views) < 2:
        raise ValueError("Fewer than two calibrated external RGB views")
    return {**{key: row[key] for key in ("sample_id", "recording", "scene", "room", "frame", "split")},
            "eye_device_master_m": list(row["eye_device_master_m"]),
            "exo_rgb_members": dict(row["exo_rgb_members"]), "views": views}


@lru_cache(maxsize=3)
def _inputs_for_split(split):
    values = [_input(row) for row in _rows(split)]
    if len(values) != EXPECTED_COUNTS[split] or len({x["sample_id"] for x in values}) != len(values):
        raise ValueError("Official input count/uniqueness mismatch: " + split)
    return values


def load_inputs(split=None):
    """Return whitelisted input rows. Do not mutate the returned cached objects."""
    if split is not None:
        return _inputs_for_split(split)
    return [row for name in SPLITS for row in _inputs_for_split(name)]


def load_labels(split=None):
    """Return independent labels keyed by sample ID; never passed to extractor."""
    result = {}
    for name in SPLITS if split is None else (split,):
        for row in _rows(name):
            _official_contract(row)
            sid = row["sample_id"]
            if sid in result:
                raise ValueError("Duplicate label identity")
            result[sid] = {**{k: row[k] for k in ("sample_id", "recording", "scene", "room", "frame", "split")},
                          "eye_device_master_m": list(row["eye_device_master_m"]),
                          "eye_master_m": list(row["eye_device_master_m"]),
                          "target_xyz_m": list(row["target_xyz_m"]),
                          "target_xyz": list(row["target_xyz_m"]),
                          "gaze_gt_master_m": list(row["target_xyz_m"]),
                          "ray_unit_master": list(row["ray_unit_master"]), "target_valid": True}
    return result


def pilot_rows():
    """Deterministic input-only coverage of all 10 rooms, splits, and view counts."""
    rows = load_inputs()
    selected, seen_ids, seen_rooms = [], set(), set()
    def add(row):
        if row["sample_id"] not in seen_ids:
            selected.append(row); seen_ids.add(row["sample_id"])
    for row in rows:
        if row["room"] not in seen_rooms:
            add(row); seen_rooms.add(row["room"])
    if len(seen_rooms) != 10:
        raise ValueError("Expected exactly ten rooms in current official cohort")
    for split in SPLITS:
        if not any(x["split"] == split for x in selected):
            add(next(x for x in rows if x["split"] == split))
    for views in (3, 5):
        if not any(len(x["views"]) == views for x in selected):
            add(next(x for x in rows if len(x["views"]) == views))
    return selected


def archive_reader():
    """Original CRC-checking positional ZIP reader, initialized without labels."""
    script = ROOT / "src/scripts/egobody_full_gt_20261021.py"
    spec = importlib.util.spec_from_file_location("_surface_selfmvgte_archive_reader", script)
    if spec is None or spec.loader is None:
        raise ImportError(str(script))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.ARCH = ARCHIVES
    return module.ArchiveReader()
