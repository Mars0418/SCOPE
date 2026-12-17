"""Read-only bridge for existing MVGT/GFIE R5 batches, used for real-data smoke tests.

These old candidates were sampled around old directions. They are explicitly
FIXTURES and must NOT be passed off as new learned-initial-direction candidates.
Raw GaT is re-read and rotated directly; local_frame/head_metadata/W1 are ignored.
"""
import numpy as np
import torch
from .model import correct_gat_vectors

def adapt_fixture(x, rows, dataset):
    from cvgte.direction_lookat import lookat_rotation, crop_centre_ray, GAT_BASIS
    from experiments.c0500_ray_v1 import gfie
    if dataset not in ("MVGT", "GFIE"):
        raise ValueError("Only original-GaT MVGT/GFIE fixtures are implemented")
    b, v = x["semantic"].shape[:2]
    if b != len(rows):
        raise ValueError("Row/batch mismatch")
    raw = np.zeros((b, v, 3), np.float32)
    correction = np.tile(np.eye(3, dtype=np.float32), (b, v, 1, 1))
    gv = np.zeros((b, v), bool)
    vm = np.zeros((b, v), bool)
    bbox = np.zeros((b, v, 4), np.float32)
    if dataset == "MVGT":
        from cvgte import w_series
        raw_table = w_series.raw_table()
    for i, row in enumerate(rows):
        if dataset == "MVGT":
            views = row["views"]
            vm[i, :len(views)] = True
            with np.load(row["feature_cache_path"]) as f:
                ids = np.flatnonzero(f["head_available"])
            vectors = np.asarray(raw_table[row["sample_id"]]["raw"], np.float32)
            if len(ids) != len(vectors):
                raise ValueError("Raw GaT/head-view mismatch")
            raw[i, ids] = vectors
            gv[i, ids] = True
        else:
            from experiments.gfie_c0400_v1 import common as oldgf
            views = oldgf.views6(row)
            vm[i, 0] = True
            with np.load(gfie.feat_path(row["sample_id"])) as f:
                raw[i, 0] = f["gat_raw"]
            gv[i, 0] = True
        for j, view in enumerate(views):
            if not vm[i, j]:
                continue
            box = view.get("head_bbox_xyxy")
            if box is not None:
                bbox[i, j] = np.asarray(box)/np.array([view["width"], view["height"]]*2)
            if gv[i, j]:
                correction[i, j] = lookat_rotation(crop_centre_ray(view)) @ GAT_BASIS
    device = x["semantic"].device
    tensor = lambda a: torch.as_tensor(a, device=device)
    world = correct_gat_vectors(tensor(raw), tensor(correction), x["RT"].float())
    out = {k: x[k] for k in ["semantic", "K", "RT", "image_hw", "head_uv",
                              "head_point_valid", "head_valid", "depth_valid"]}
    out.update(eye_xyz_cm=x["eye_xyz"], scene_scale_cm=x["scene_scale_m"],
               depth_cm=x["depth_m"], query_xyz_cm=x["query_xyz_m"], query_mask=x["query_mask"],
               view_mask=tensor(vm), head_bbox_norm=tensor(bbox),
               gat_vector_world=world, gat_valid=tensor(gv))
    return out

def adapt_labels(y):
    result=dict(target_xyz_cm=y["target_xyz"], target_valid=y["target_valid"])
    if "inout" in y:
        result.update(inout=y["inout"], inout_valid=y["inout_valid"])
    return result
