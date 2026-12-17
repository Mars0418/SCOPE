"""GFIE official model bridge for MVGT, created 2026-10-26.

Imports the unmodified GPL-3.0 GFIE implementation (Hu et al., CVPR 2023).
All external geometry here is in metres.  Camera XYZ uses x right, y down,
z forward.  No GT gaze point or GT eye is accepted by format_input.

Adaptations recorded explicitly:
* use estimated eye, metric Pi3X depth, and undistorted MVGT RGB;
* heatmap/direction supervision may have separate validity masks;
* invalid 3D depth proposals cause abstention (never a fictitious origin);
* training augmentation is photometric only; crop/flip/jitter are disabled
  to preserve the separately rectified high-resolution head crop geometry.
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import sys
from pathlib import Path
from functools import lru_cache
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from torchvision.transforms import functional as TF

ROOT = Path(__file__).resolve().parents[3]
OFFICIAL_DIR = ROOT / "third_party/gfie_official_v1"
DEFAULT_CHECKPOINT = ROOT / "models/gfie_official_v1/reproduced/gfiemodel.pt.tar"
OFFICIAL_COMMIT = "75907211f8608708ee59b35a50e2f36c0f6b143e"
INPUT_SIZE = 224
OUTPUT_SIZE = 64
OFFICIAL_TRAINING = {
    "optimizer": "Adam", "lr": 1e-4, "weight_decay": 1e-4,
    "batch_size": 32, "epochs": 20, "scheduler": None,
    "freeze": [], "heatmap_weight": 10000.0, "direction_weight": 10.0,
    "heatmap_sigma": 3, "proposal_ratio": 0.1,
}

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()

@lru_cache(maxsize=1)
def _img_utils():
    spec = importlib.util.spec_from_file_location(
        "_gfie_official_img_utils", OFFICIAL_DIR / "utils/img_utils.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

@lru_cache(maxsize=1)
def _official_decoder():
    # Extract this function from the pinned original file rather than importing
    # the repository-wide generic "utils" package or its dataset dependencies.
    source = (OFFICIAL_DIR / "utils/infer_engine.py").read_text()
    tree = ast.parse(source)
    fn = next(x for x in tree.body if isinstance(x, ast.FunctionDef)
              and x.name == "strategy3dGazeFollowing")
    scope = {"np": np, "img_utils": _img_utils()}
    exec(compile(ast.Module(body=[fn], type_ignores=[]),
                 str(OFFICIAL_DIR / "utils/infer_engine.py"), "exec"), scope)
    return scope["strategy3dGazeFollowing"]

def build_model(checkpoint=None, device="cpu"):
    """Load full GFIE state_dict strictly; None means our explicitly reproduced checkpoint.

    Does not download, change CUDA_VISIBLE_DEVICES, or initialize ImageNet/Gaze360
    backbones in place of the complete GFIE checkpoint.
    """
    checkpoint = DEFAULT_CHECKPOINT if checkpoint is None else Path(checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Missing full reproduced GFIE checkpoint: {checkpoint}")
    if str(OFFICIAL_DIR) not in sys.path:
        sys.path.insert(0, str(OFFICIAL_DIR))
    from gfiemodel.gfienet import GFIENet
    model = GFIENet(pretrained=False)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = payload.get("state_dict") if isinstance(payload, dict) else None
    if not isinstance(state, dict):
        raise ValueError("Expected official full checkpoint with state_dict")
    expected = ("egd_module.fc.0.weight", "ggh_module.encoder.conv1.weight",
                "ggh_module.decoder.conv4.weight")
    if not all(k in state for k in expected):
        raise ValueError("Checkpoint is not the complete GFIE model")
    model.load_state_dict(state, strict=True)
    model.gfie_checkpoint_path = str(checkpoint)
    model.gfie_checkpoint_sha256 = sha256(checkpoint)
    model.gfie_checkpoint_epoch = payload.get("epoch")
    return model.to(device)

def original_loss(outputs, target_heatmap, target_direction,
                  heatmap_valid=None, direction_valid=None):
    """Original 10000*MSE + 10*(1-cos), with optional per-row masks.

    Returns differentiable scalar loss and individual unweighted terms.
    Unlike the original .squeeze(), batch size one preserves the batch axis.
    Each supervised term is averaged over the rows valid for that term.
    """
    heat = outputs["pred_heatmap"]
    if heat.ndim == 4:
        heat = heat[:, 0]
    vec = outputs["pred_gazevector"]
    target_heatmap = target_heatmap.to(device=heat.device, dtype=heat.dtype)
    target_direction = target_direction.to(device=vec.device, dtype=vec.dtype)
    if target_heatmap.ndim == 4:
        target_heatmap = target_heatmap[:, 0]
    b = heat.shape[0]
    hm = torch.ones(b, device=heat.device, dtype=torch.bool) if heatmap_valid is None else torch.as_tensor(heatmap_valid, device=heat.device, dtype=torch.bool)
    dm = torch.ones(b, device=vec.device, dtype=torch.bool) if direction_valid is None else torch.as_tensor(direction_valid, device=vec.device, dtype=torch.bool)
    if heat.shape != target_heatmap.shape or vec.shape != target_direction.shape:
        raise ValueError("GFIE target dimensions do not match outputs")
    mse = ((heat[hm] - target_heatmap[hm]) ** 2).mean() if hm.any() else heat.sum() * 0
    cos = (1 - F.cosine_similarity(vec[dm], target_direction[dm], dim=1, eps=1e-8)).mean() if dm.any() else vec.sum() * 0
    return {"loss": 10000 * mse + 10 * cos,
            "heatmap_mse": mse, "direction_cosine": cos,
            "heatmap_count": int(hm.sum().item()), "direction_count": int(dm.sum().item())}

def _campara(K):
    a = np.asarray(K, dtype=np.float64)
    if a.shape == (4,):
        return a
    if a.shape != (3, 3):
        raise ValueError("K must be 3x3, or [fx,fy,cx,cy]")
    return np.array([a[0, 0], a[1, 1], a[0, 2], a[1, 2]])

def make_heatmap(target_uv_norm, output_size=64, sigma=3):
    uv = np.asarray(target_uv_norm, dtype=float)
    if uv.shape != (2,) or not np.isfinite(uv).all():
        raise ValueError("target_uv_norm must contain two finite values")
    return _img_utils().draw_labelmap(torch.zeros(output_size, output_size),
              uv * output_size, sigma, type="Gaussian").float()

def expand_head_bbox(head_bbox):
    """Official sequential expansion: left/top .10, right/bottom .11."""
    return np.asarray(_img_utils().expand_head_box(
        np.asarray(head_bbox, dtype=float).tolist(), [0, 0], k=0.1))

def format_input(rgb, depth_m, K, eye_camera_m, head_bbox, training=False,
                 rng=None, head_rgb=None):
    """Format one sample; K corresponds to the depth image grid.

    RGB/head_bbox use RGB pixel coordinates. If head_rgb is supplied it MUST
    already be cropped at the once-expanded official bbox, and will not be
    expanded/cropped again. RGB and depth can have different aligned image
    sizes; the matrixT backprojection uses the depth grid calibration.
    """
    img = Image.fromarray(np.asarray(rgb, dtype=np.uint8)).convert("RGB")
    width, height = img.size
    depth = np.array(depth_m, dtype=np.float32, copy=True)
    if depth.ndim != 2:
        raise ValueError("depth_m must be a 2D camera-z depth image")
    depth[~np.isfinite(depth) | (depth <= 0)] = 0
    eye = np.asarray(eye_camera_m, dtype=np.float64)
    if eye.shape != (3,) or not np.isfinite(eye).all():
        raise ValueError("estimated eye must be finite camera xyz")
    bbox = expand_head_bbox(head_bbox)
    if bbox.shape != (4,) or not np.isfinite(bbox).all() or bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
        raise ValueError("head bbox must be a nonempty finite xyxy rectangle")
    head = img.crop(tuple(int(v) for v in bbox)) if head_rgb is None else Image.fromarray(np.asarray(head_rgb, dtype=np.uint8)).convert("RGB")
    if training:
        rng = np.random if rng is None else rng
        if rng.random() <= 0.5:
            factors = [rng.uniform(.5, 1.5), rng.uniform(.5, 1.5), rng.uniform(0, 1.5)]
            for f, factor in zip((TF.adjust_brightness, TF.adjust_contrast, TF.adjust_saturation), factors):
                img = f(img, factor)
                head = f(head, factor)
    transform = transforms.Compose([
        transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([.485, .456, .406], [.229, .224, .225])])
    headloc = _img_utils().get_head_box_channel(
        *bbox, width, height, resolution=INPUT_SIZE, coordconv=False).unsqueeze(0)
    d224 = np.asarray(Image.fromarray(depth).resize(
        (INPUT_SIZE, INPUT_SIZE), Image.Resampling.BICUBIC))
    fx, fy, cx, cy = _campara(K)
    dh, dw = depth.shape
    xx, yy = np.meshgrid(np.arange(INPUT_SIZE, dtype=float),
                         np.arange(INPUT_SIZE, dtype=float))
    xyz = np.dstack(((xx * dw / INPUT_SIZE - cx) * d224 / fx,
                     (yy * dh / INPUT_SIZE - cy) * d224 / fy, d224))
    matrix = xyz - eye
    norm = np.linalg.norm(matrix, axis=2, keepdims=True)
    norm[norm <= 0] = 1
    matrix = matrix / norm
    # Official GFIE keeps zero-depth matrixT vectors; preserve that behavior.
    return {"simg": transform(img), "himg": transform(head),
            "headloc": headloc, "matrixT": torch.from_numpy(matrix).float(),
            "depthmap": depth, "eye3d": eye, "K": np.asarray(K),
            "head_bbox_expanded_xyxy": bbox}

def decode3d_official_exact(heatmap, direction, depth_m, K, eye_camera_m, ratio=0.1):
    """Call untouched official decoder (for audited equivalence tests only)."""
    return _official_decoder()(np.asarray(depth_m), np.asarray(heatmap).squeeze(),
        np.asarray(direction).reshape(3), np.asarray(eye_camera_m).reshape(3),
        _campara(K), ratio=ratio)

def decode3d(heatmap, direction, depth_m, K, eye_camera_m,
             depth_valid=None, ratio=0.1):
    """Official proposal/argmax geometry with explicit invalid-depth abstention.

    For a fully valid proposal and unit direction, the output equals the official
    function. Network direction is returned separately from direction to the
    decoded 3D target.
    """
    heat = np.asarray(heatmap).squeeze()
    direction = np.asarray(direction, dtype=np.float64).reshape(3)
    depth = np.asarray(depth_m)
    eye = np.asarray(eye_camera_m, dtype=np.float64).reshape(3)
    base = {"valid": False, "reason": None, "pred_point_camera_m": None,
            "pred_uv_norm": None, "pred_direction_from_point": None,
            "raw_direction_camera": direction.tolist(), "proposal_valid_count": 0}
    if heat.ndim != 2 or not np.isfinite(heat).all():
        return {**base, "reason": "nonfinite_or_invalid_heatmap"}
    if not np.isfinite(direction).all() or np.linalg.norm(direction) <= 1e-12:
        return {**base, "reason": "invalid_network_direction"}
    if not np.isfinite(eye).all() or depth.ndim != 2:
        return {**base, "reason": "invalid_input_geometry"}
    H, W = depth.shape
    oh, ow = heat.shape
    vy, ux = np.unravel_index(heat.argmax(), heat.shape)
    uv_norm = np.array([ux / ow, vy / oh], dtype=np.float64)
    base["pred_uv_norm"] = uv_norm.tolist()
    center_x, center_y = ux * W / ow, vy * H / oh
    u0, u1 = center_x - W * ratio / 2, center_x + W * ratio / 2
    v0, v1 = center_y - H * ratio / 2, center_y + H * ratio / 2
    if u0 < 0:
        u0, u1 = 0, W * ratio
    elif u1 > W:
        u1, u0 = W, W - W * ratio
    if v0 < 0:
        v0, v1 = 0, H * ratio
    elif v1 > H:
        v1, v0 = H, H - H * ratio
    u0, u1, v0, v1 = map(int, (u0, u1, v0, v1))
    z = depth[v0:v1, u0:u1]
    good = np.isfinite(z) & (z > 0)
    if depth_valid is not None:
        mask = np.asarray(depth_valid, dtype=bool)
        if mask.shape != depth.shape:
            raise ValueError("depth_valid shape mismatch")
        good &= mask[v0:v1, u0:u1]
    xx, yy = np.meshgrid(np.arange(u0, u1), np.arange(v0, v1))
    fx, fy, cx, cy = _campara(K)
    xyz = np.dstack(((xx - cx) * z / fx, (yy - cy) * z / fy, z))
    vectors = xyz - eye
    norms = np.linalg.norm(vectors, axis=2)
    good &= np.isfinite(vectors).all(axis=2) & (norms > 1e-12)
    n = int(good.sum())
    base["proposal_valid_count"] = n
    if not n:
        return {**base, "reason": "no_valid_depth_in_proposal"}
    unit = vectors / np.maximum(norms[..., None], 1e-12)
    similarities = unit @ direction
    similarities[~good] = -np.inf
    j, i = np.unravel_index(similarities.argmax(), similarities.shape)
    return {**base, "valid": True, "reason": None,
            "pred_point_camera_m": xyz[j, i].tolist(),
            "pred_direction_from_point": unit[j, i].tolist(),
            "proposal_xyxy": [u0, v0, u1, v1]}
