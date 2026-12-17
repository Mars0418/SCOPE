"""Frozen Self-MVGTE inputs from RGB/calibration and the measured device proxy.

CPU construction is supported. Models are loaded lazily by extract(); no
surface target, gaze ray, measured Kinect depth, or target distance is accepted.
Storage and per-shard retries are owned by the outer preparation driver.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import struct
import time
import zlib
import numpy as np
from . import geometry as geo

ROOT = Path("/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project")
CAMERAS = ("master", "sub_1", "sub_2", "sub_3", "sub_4")
TEACHER_REL = "outputs/selfmvgte_reproduce_v1/paper_uniform_v1/source_training/T02/paper_uniform/best_loss.pt"
TEACHER_SHA256 = "1c690e317c3a363106287f84a069d8e228c13d6a131f59b26b89845cc5e99d47"
INPUT_KEYS = {"sample_id", "recording", "scene", "room", "frame", "split", "exo_rgb_members", "eye_device_master_m", "views"}
VIEW_KEYS = {"camera", "slot", "K", "RT", "distortion", "width", "height", "rgb_entry"}
POLICY = dict(version="device-surface-selfmvgte-input-v1", size=448, cameras=list(CAMERAS),
    eye="device head-pose translation directly in master Kinect RGB metres; no triangulation replacement",
    head="30cm camera-facing box with device point at (.5,.4), clipped to undistorted image",
    backbone="frozen DINOv2 ViT-L 448 full maps; FP32 inference, FP16 stored",
    direction="official GaT, diag(-1,-1,1), true inverse extrinsic, equal unit mean; no W1/look-at",
    geometry="DA3-large-1.1 calibrated RGB; median eye camera-Z / median head-box depth scale alignment",
    range="central-ray frustum union capped by P99 eye-to-DA3 surface extent at stride8; lower .15m",
    candidates="5x5 tangent rays +/-12deg and 48 distances; no surface selection or GT input",
    teacher="source-validated GF15+mixed8 GaT-token; paper_uniform epoch8, frozen",
    teacher_sha256=TEACHER_SHA256, minimum_rgb_views=3, minimum_head_views=1,
    stored="lossless NPZ compression of FP16 feature/depth arrays; other geometry FP32",
    forbidden="surface targets, gaze rays, recovered distance, and measured Kinect depth")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for part in iter(lambda: f.read(8*1024*1024), b""):
            h.update(part)
    return h.hexdigest()


def source_provenance(project_root=ROOT):
    base = Path(__file__).parent
    sources = {n: digest(base/n) for n in ("extract.py", "geometry.py", "inputs.py", "common.py") if (base/n).exists()}
    relatives = ["src/cvgte/adapters.py", "src/experiments/selfmvgte_reproduce_v1/source_probe.py",
                 "src/experiments/selfmvgte_reproduce_v1/mixed_teacher.py", "src/experiments/selfmvgte_paper_v2/teacher.py",
                 "outputs/assets/manifest.json"]
    for relative in relatives:
        path = Path(project_root)/relative
        if not path.is_file():
            raise FileNotFoundError(path)
        sources[relative] = digest(path)
    body = dict(policy=POLICY, sources=sources)
    body["sha256"] = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    return body


class RGBReader:
    """Read verified ZIP members by existing offsets, without loading giant TOC."""
    def __init__(self, root):
        self.path = Path(root)/"data/egobody_full/archives/kinect_color.zip"
        self.handle = None

    def read(self, entry, expected_name):
        if len(entry) != 6:
            raise ValueError("invalid_RGB_ZIP_entry")
        offset, compressed, size, crc, method, name = entry
        if name != expected_name or not name.startswith("kinect_color/"):
            raise ValueError("RGB_member_identity_mismatch")
        if self.handle is None:
            self.handle = self.path.open("rb")
        f = self.handle
        f.seek(int(offset)); header = f.read(30)
        if len(header) != 30 or header[:4] != b"PK\x03\x04":
            raise ValueError("bad_RGB_ZIP_header")
        flags = struct.unpack_from("<H", header, 6)[0]
        if flags & 1:
            raise ValueError("encrypted_RGB_ZIP_entry")
        fn, extra = struct.unpack_from("<HH", header, 26)
        if f.read(fn).decode("utf-8") != name:
            raise ValueError("RGB_ZIP_offset_mismatch")
        f.seek(extra, 1); data = f.read(int(compressed))
        if len(data) != compressed:
            raise ValueError("truncated_RGB_member")
        raw = zlib.decompress(data, -15) if method == 8 else data if method == 0 else None
        if raw is None or len(raw) != size or zlib.crc32(raw) & 0xffffffff != crc:
            raise ValueError("RGB_member_crc_or_size_mismatch")
        return raw

    def close(self):
        if self.handle:
            self.handle.close(); self.handle = None


class Extractor:
    def __init__(self, project_root=ROOT, device="cuda", *, root=None):
        self.root = Path(root if root is not None else project_root)
        self.device = device
        self.reader = RGBReader(self.root)
        self.provenance = source_provenance(self.root)
        self.source_hash = self.provenance["sha256"]
        self.loaded = False
        self.remaps = {}
        self.load_seconds = None

    def close(self):
        self.reader.close()

    def _load(self):
        if self.loaded:
            return
        import torch
        import cv2
        from experiments.selfmvgte_reproduce_v1 import mixed_teacher as mixed
        from experiments.selfmvgte_paper_v2 import teacher as old
        from cvgte.adapters import MultiViewDepth
        if not str(self.device).startswith("cuda") or not torch.cuda.is_available():
            raise RuntimeError("Slurm_GPU_allocation_required_for_extract")
        if torch.cuda.device_count() != 1:
            raise RuntimeError("one_allocated_GPU_per_extraction_worker_required")
        started = time.monotonic()
        path = self.root/TEACHER_REL
        if digest(path) != TEACHER_SHA256:
            raise RuntimeError("frozen_teacher_checkpoint_hash_mismatch")
        torch.set_num_threads(2); cv2.setNumThreads(1)
        self.teacher, self.transform, self.gat = mixed.build("T02")
        # This trusted local checkpoint includes saved RNG/config alongside tensors.
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        old.load_decoder(self.teacher, checkpoint["state_dict"])
        if int(checkpoint["epoch"]) != 8:
            raise RuntimeError("frozen_teacher_epoch_mismatch")
        del checkpoint
        self.teacher.eval().requires_grad_(False)
        self.gat.model.eval().requires_grad_(False)
        self.depth = MultiViewDepth(self.root, device=self.device)
        self.depth.model.eval().requires_grad_(False)
        self.loaded = True
        self.load_seconds = time.monotonic()-started

    def _undistort(self, raw, K, distortion, width, height, key):
        import cv2
        original_h, original_w = raw.shape[:2]
        k = np.asarray(K, np.float64).copy()
        k[0] *= width/original_w; k[1] *= height/original_h
        dist = np.asarray(distortion, np.float64)
        if not dist.size:
            dist = np.zeros(5)
        cache_key = (key, width, height, original_w, original_h, k.tobytes(), dist.tobytes())
        if cache_key not in self.remaps:
            self.remaps[cache_key] = cv2.initUndistortRectifyMap(k, dist, None, k, (width, height), cv2.CV_32FC1)
            # Only keep a small number of recording/view maps; 16 workers must not
            # accumulate all native-resolution maps for every recording.
            if len(self.remaps) > 16:
                self.remaps.pop(next(iter(self.remaps)))
        small = raw if (original_w, original_h) == (width, height) else cv2.resize(raw, (width, height), interpolation=cv2.INTER_AREA)
        return cv2.remap(small, *self.remaps[cache_key], interpolation=cv2.INTER_LINEAR), k

    def extract(self, row):
        unexpected = set(row)-INPUT_KEYS
        if unexpected:
            raise ValueError("nonallowlisted_input_keys:"+",".join(sorted(unexpected)))
        required = {"sample_id", "recording", "scene", "frame", "eye_device_master_m", "views", "exo_rgb_members"}
        if not required <= set(row):
            raise ValueError("missing_input_fields:"+",".join(sorted(required-set(row))))
        eye = np.asarray(row["eye_device_master_m"], np.float64)
        if eye.shape != (3,) or not np.isfinite(eye).all():
            raise ValueError("invalid_device_eye")
        views = sorted(row["views"], key=lambda v: int(v["slot"]))
        if not 3 <= len(views) <= 5 or len({v["camera"] for v in views}) != len(views):
            raise ValueError("requires_3_to_5_distinct_calibrated_RGB_views")
        for v in views:
            if set(v)-VIEW_KEYS:
                raise ValueError("nonallowlisted_view_fields:"+",".join(sorted(set(v)-VIEW_KEYS)))
            if CAMERAS[int(v["slot"])] != v["camera"]:
                raise ValueError("camera_slot_mismatch")
        self._load()
        import cv2
        import torch
        from PIL import Image
        started = time.monotonic(); phases = {}; tick = started
        images, pil_images, Ks, RTs, boxes, heads, head_ids = [], [], [], [], [], [], []
        metadata_views = []
        for i, v in enumerate(views):
            camera = v["camera"]
            entry = v["rgb_entry"]
            data = self.reader.read(entry, row["exo_rgb_members"][camera])
            raw = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if raw is None:
                raise ValueError("RGB_decode_failed:"+camera)
            raw = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
            h, w = raw.shape[:2]
            if int(v.get("width", 0)) not in (0, w) or int(v.get("height", 0)) not in (0, h):
                raise ValueError("RGB_dimensions_mismatch")
            k = np.asarray(v["K"], np.float64); rt = np.asarray(v["RT"], np.float64)
            if k.shape != (3, 3) or rt.shape != (3, 4) or not np.isfinite(k).all() or not np.isfinite(rt).all() or abs(np.linalg.det(rt[:, :3])) < 1e-6:
                raise ValueError("invalid_RGB_calibration")
            small, canonical_k = self._undistort(raw, k, v["distortion"], 448, 448, (row["recording"], camera))
            images.append(small); pil_images.append(Image.fromarray(small)); Ks.append(canonical_k); RTs.append(rt)
            uv, z = geo.project(eye, k, rt)
            box = None
            if z > 0 and np.isfinite(uv).all() and 0 <= uv[0] < w and 0 <= uv[1] < h:
                bw, bh = k[0, 0]*.30/z, k[1, 1]*.30/z
                box = np.array([uv[0]-.5*bw, uv[1]-.4*bh, uv[0]+.5*bw, uv[1]+.6*bh])
                box[[0, 2]] = np.clip(box[[0, 2]], 0, w)
                box[[1, 3]] = np.clip(box[[1, 3]], 0, h)
                if min(box[2]-box[0], box[3]-box[1]) < 8:
                    box = None
            if box is not None:
                full, _ = self._undistort(raw, k, v["distortion"], w, h, (row["recording"], camera))
                heads.append(Image.fromarray(full)); head_ids.append(i)
                boxes.append((box/np.array([w, h, w, h])).tolist())
            else:
                boxes.append(None)
            metadata_views.append(dict(camera=camera, slot=int(v["slot"]), width=w, height=h,
                rgb_member=entry[-1], head_bbox_undistorted=None if box is None else box.tolist(),
                device_projection_uv=uv.tolist() if np.isfinite(uv).all() else None,
                device_camera_z_m=float(z)))
        if not head_ids:
            raise ValueError("no_valid_device_head_box_for_GaT")
        K = np.asarray(Ks); RT = np.asarray(RTs); available = np.array([b is not None for b in boxes])
        phases["read_RGB_undistort_head_seconds"] = time.monotonic()-tick; tick = time.monotonic()
        with torch.inference_mode():
            camera_direction = self.gat.infer(heads, [metadata_views[i]["head_bbox_undistorted"] for i in head_ids]).float().cpu().numpy()
            direction, world_views = geo.world_directions(camera_direction, RT[head_ids])
            scale = geo.scale_from_eye(eye, RT)
            feature_batches = []
            # Microbatch two real camera images; no backbone work on padding.
            for offset in range(0, len(images), 2):
                tensor = torch.stack([self.transform(im) for im in pil_images[offset:offset+2]]).to(self.device)
                feature_batches.append(self.teacher.backbone(tensor))
            features = torch.cat(feature_batches)
            if features.shape != (len(images), 1024, 32, 32) or not torch.isfinite(features).all():
                raise ValueError("invalid_DINO_feature_maps")
            # Teacher is run only for views with an actual device-defined head.
            teacher_directions = geo.unit(np.einsum("cij,j->ci", RT[head_ids, :, :3], direction))*np.array([-1., -1., 1.])
            heat, inside = self.teacher.from_features(features[head_ids], [boxes[i] for i in head_ids],
                torch.from_numpy(teacher_directions.astype(np.float32)).to(self.device))
            if heat.shape[-2:] != (448, 448):
                heat = torch.nn.functional.interpolate(heat[:, None], (448, 448), mode="bilinear", align_corners=False).squeeze(1)
            if not torch.isfinite(heat).all() or not torch.isfinite(inside).all():
                raise ValueError("nonfinite_teacher_output")
            peak = heat.flatten(1).argmax(-1).cpu().numpy()
            pseudo_uv = np.zeros((len(images), 2), np.float32)
            pseudo_inout = np.zeros(len(images), np.float32)
            pseudo_uv[head_ids] = np.c_[(peak % 448+.5)/448, (peak//448+.5)/448]
            pseudo_inout[head_ids] = inside.float().cpu().numpy()
            semantic = features.half().cpu().numpy()
            del features, feature_batches, heat, inside
        phases["GaT_DINO_teacher_seconds"] = time.monotonic()-tick; tick = time.monotonic()
        ext = np.tile(np.eye(4, dtype=np.float32), (len(images), 1, 1)); ext[:, :3] = RT
        with torch.inference_mode():
            predicted = self.depth.infer(images, ext, K.astype(np.float32))
        if predicted.intrinsics is None or len(predicted.depth) != len(images):
            raise ValueError("DA3_missing_intrinsics_or_views")
        yy, xx = np.mgrid[:448, :448]; pixels = np.stack([xx, yy, np.ones_like(xx)], -1)
        depth = []
        for i, value in enumerate(predicted.depth):
            mapping = pixels @ (np.asarray(predicted.intrinsics[i]) @ np.linalg.inv(K[i])).T
            dep = cv2.remap(np.asarray(value, np.float32), (mapping[..., 0]/mapping[..., 2]).astype(np.float32),
                (mapping[..., 1]/mapping[..., 2]).astype(np.float32), cv2.INTER_LINEAR)
            depth.append(dep)
        depth = np.asarray(depth, np.float32)
        depth = np.where(np.isfinite(depth) & (depth > 0), depth, 0.)
        ratios = []
        for i in head_ids:
            b = np.asarray(boxes[i])*448
            x1, y1 = np.clip(np.floor(b[:2]).astype(int), 0, 448)
            x2, y2 = np.clip(np.ceil(b[2:]).astype(int), 0, 448)
            patch = depth[i, y1:y2, x1:x2]
            good = np.isfinite(patch) & (patch > 0)
            zeye = (RT[i, :, :3]@eye+RT[i, :, 3])[2]
            if good.any() and zeye > 0:
                ratios.append(float(zeye/np.median(patch[good])))
        if not ratios:
            raise ValueError("no_valid_DA3_head_bbox_for_device_scale")
        factor = float(np.median(ratios)); depth *= factor
        if not np.isfinite(depth).all() or (depth > np.finfo(np.float16).max).any():
            raise ValueError("nonfinite_or_unrepresentable_metric_depth")
        interval, bounds_info = geo.finite_interval(eye, direction, K, RT, depth)
        rays = geo.cone_rays(direction)
        # Check support on the actual FP16 depth used by subsequent training.
        depth16 = depth.astype(np.float16)
        valid = geo.reference_support(eye, rays, interval, K, RT, depth16)
        if not valid.any():
            raise ValueError("no_supported_uniform_candidate")
        pseudo_valid, pseudo_angles = geo.pseudo_filter(eye, direction, scale, K, RT, pseudo_uv, pseudo_inout, available)
        phases["DA3_scale_bounds_support_seconds"] = time.monotonic()-tick
        slot = [int(v["slot"]) for v in views]
        arrays = dict(semantic=np.zeros((5, 1024, 32, 32), np.float16), depth_m=np.zeros((5, 448, 448), np.float16),
            depth_valid=np.zeros((5, 448, 448), bool), K=np.tile(np.eye(3, dtype=np.float32), (5, 1, 1)),
            RT=np.concatenate([np.tile(np.eye(3, dtype=np.float32), (5, 1, 1)), np.zeros((5, 3, 1), np.float32)], axis=-1),
            image_hw=np.full((5, 2), 448, np.float32), eye_xyz_m=eye.astype(np.float32),
            direction_world=direction.astype(np.float32), rays_world=rays, points_per_ray=np.int32(48),
            distance_interval_m=interval, scene_scale_m=np.float32(scale), head_available=np.zeros(5, bool),
            view_available=np.zeros(5, bool), camera_directions_gat=np.zeros((5, 3), np.float32),
            pseudo_uv=np.zeros((5, 2), np.float32), pseudo_inout=np.zeros(5, np.float32),
            pseudo_location_valid=np.zeros(5, bool), pseudo_inout_valid=np.zeros(5, bool),
            pseudo_direction_error_deg=np.full(5, np.nan, np.float32), valid=np.zeros((5, 1200), bool),
            depth_alignment_scale=np.float32(factor), cache_version=np.int32(3),
            sample_id=np.asarray(row["sample_id"]), provenance_sha256=np.asarray(self.source_hash))
        for key, value in [("semantic", semantic), ("depth_m", depth16), ("depth_valid", depth16 > 0),
                           ("K", K), ("RT", RT), ("head_available", available), ("pseudo_uv", pseudo_uv),
                           ("pseudo_inout", pseudo_inout), ("pseudo_location_valid", pseudo_valid),
                           ("pseudo_inout_valid", available), ("pseudo_direction_error_deg", pseudo_angles), ("valid", valid)]:
            arrays[key][slot] = value
        arrays["view_available"][slot] = True
        arrays["camera_directions_gat"][[slot[i] for i in head_ids]] = camera_direction
        if not np.isfinite(arrays["semantic"]).all():
            raise ValueError("FP16_feature_overflow")
        metadata = dict(status="ready", sample_id=row["sample_id"], recording=row["recording"], scene=row["scene"],
            room=row.get("room", row["scene"]), frame=int(row["frame"]), split=row.get("split"),
            coordinate_frame="master_Kinect_RGB", unit="m", eye_source="hololens_head_pose_translation",
            eye_device_master_m=eye.tolist(), eye_input_max_abs_error_m=float(np.max(np.abs(arrays["eye_xyz_m"]-eye))),
            views=metadata_views, head_cameras=[views[i]["camera"] for i in head_ids],
            present_cameras=[v["camera"] for v in views], scene_scale_m=float(scale), depth_alignment_scale=factor,
            head_depth_ratios=ratios, bounds=bounds_info, supported_uniform_candidates=int(valid.any(0).sum()),
            pseudo_location_views=int(pseudo_valid.sum()), inout_views=int(available.sum()),
            baseline_direction_world=direction.tolist(), world_direction_views=world_views.tolist(),
            seconds=time.monotonic()-started, timing=phases, model_load_seconds=self.load_seconds,
            uncompressed_array_bytes=sum(a.nbytes for a in arrays.values()),
            peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(), source_hash=self.source_hash,
            teacher_checkpoint_sha256=TEACHER_SHA256, policy=POLICY)
        return arrays, metadata
