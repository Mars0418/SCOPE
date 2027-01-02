"""Sample surface candidates near gaze rays with a fixed budget."""

import ctypes
import hashlib
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

BUDGET = 400
RAY = dict(
    uniform_fraction=0.1,
    max_deg=90.0,
    head_radius_cm=15.0,
    ray_tolerance_deg=1.0,
    rays_per_round=2000,
    max_rounds=20,
)


def _load_counter():
    library = Path(__file__).with_name("pair_count.so")
    if not library.is_file():
        return None
    fn = ctypes.CDLL(str(library)).count_pairs
    array = np.ctypeslib.ndpointer
    fn.argtypes = [
        array(np.int64, ndim=2, flags="C_CONTIGUOUS"), ctypes.c_int64,
        array(np.float64, ndim=1, flags="C_CONTIGUOUS"), ctypes.c_double,
        ctypes.c_int64, array(np.int64, ndim=1, flags="C_CONTIGUOUS"),
    ]
    fn.restype = None
    return fn


_native_counter = _load_counter()


def count_occluders(pairs, distances, margin):
    counts = np.zeros(len(distances), dtype=np.int64)
    for start in range(0, len(pairs), 65536):
        left, right = pairs[start : start + 65536].T
        np.add.at(counts, left[distances[left] > distances[right] + margin], 1)
        np.add.at(counts, right[distances[right] > distances[left] + margin], 1)
    return counts


def visible_ids(cloud, eye, scale, ids, cone_deg=1.0, margin=0.02, rank=3, _precomputed=None):
    """Exact rank criterion via unordered angular-neighbor pairs, no Python per-point sort.
    Original rejects i iff distance_i > kth_distance + margin*scale.
    Equivalently >=rank neighbors j satisfy distance_i > distance_j + margin*scale.
    Self cannot occlude itself for nonnegative margin. Preserve addition order.
    """
    if len(ids) == 0:
        return (ids, dict(pool=0, visible=0))
    if margin * scale < 0 or rank < 1:
        raise ValueError("nonnegative margin and positive rank required")
    if _precomputed is None:
        v = cloud[ids].astype(float) - eye
        t = np.linalg.norm(v, axis=-1)
        u = v / t[:, None]
    else:
        t, u = _precomputed
    chord = 2 * np.sin(np.deg2rad(cone_deg) / 2)
    pairs = cKDTree(u).query_pairs(chord, eps=0, output_type="ndarray")
    if _native_counter is None:
        count = count_occluders(pairs, t, margin * scale)
    else:
        # Only the threshold matters: the native kernel saturates at rank.
        count = np.zeros(len(t), dtype=np.int64)
        _native_counter(
            np.ascontiguousarray(pairs, dtype=np.int64), len(pairs),
            np.ascontiguousarray(t, dtype=np.float64), float(margin * scale), rank, count,
        )
    keep = count < rank
    return (ids[keep], dict(pool=int(len(ids)), visible=int(keep.sum())))


def _basis(d):
    d = d / np.linalg.norm(d)
    ref = np.array([0.0, 1.0, 0.0]) if abs(d[1]) < 0.99 else np.array([1.0, 0.0, 0.0])
    r = np.cross(d, ref)
    r /= np.linalg.norm(r)
    return (d, r, np.cross(r, d))


def ray_select(
    cloud, eye, direction, interval, scale, sid, sigma_deg, budget=BUDGET, cfg=RAY, law="halfnormal"
):
    cloud = np.asarray(cloud, np.float32)
    eye = np.asarray(eye, float)
    vectors = cloud.astype(float) - eye
    radius = np.linalg.norm(vectors, axis=-1)
    ids = np.flatnonzero(
        np.isfinite(cloud).all(-1)
        & (radius >= interval[0])
        & (radius <= interval[1])
        & (radius > 0)
    )
    n0 = len(ids)
    ids = ids[radius[ids] > cfg["head_radius_cm"]]
    n_head = n0 - len(ids)
    unit = vectors[ids] / radius[ids, None]
    vis, info = visible_ids(cloud, eye, scale, ids, _precomputed=(radius[ids], unit))
    meta = dict(
        pool=n0,
        head_removed=int(n_head),
        visible=int(len(vis)),
        sigma_deg=float(sigma_deg),
        law=law,
        rays=0,
        hits=0,
    )
    if len(vis) == 0:
        return (np.zeros((0, 3), np.float32), vis, meta)
    u = unit[np.searchsorted(ids, vis)]
    tree = cKDTree(u)
    d, r, up = _basis(np.asarray(direction, float))
    rng = np.random.default_rng(
        int.from_bytes(hashlib.sha256(f"ray42:{sid}".encode()).digest()[:8], "little")
    )
    tol = 2 * np.sin(np.deg2rad(cfg["ray_tolerance_deg"]) / 2)
    mx = np.deg2rad(cfg["max_deg"])
    s = np.deg2rad(sigma_deg)
    chosen = []
    seen = set()
    for _ in range(cfg["max_rounds"]):
        m = cfg["rays_per_round"]
        uni = rng.random(m) < cfg["uniform_fraction"]
        draw = (
            (lambda k: np.abs(rng.normal(0, s, k)))
            if law == "halfnormal"
            else lambda k: s * np.sqrt(-2 * np.log1p(-rng.random(k)))
        )
        th = draw(m)
        while (th > mx).any():
            k = th > mx
            th[k] = draw(k.sum())
        th[uni] = np.arccos(rng.uniform(np.cos(mx), 1, uni.sum()))
        ph = rng.uniform(0, 2 * np.pi, m)
        rays = np.cos(th)[:, None] * d + np.sin(th)[:, None] * (
            np.cos(ph)[:, None] * r + np.sin(ph)[:, None] * up
        )
        dist, j = tree.query(rays, k=1, workers=1)
        meta["rays"] += m
        for dd, jj in zip(dist, j):
            if dd <= tol:
                meta["hits"] += 1
                if jj not in seen:
                    seen.add(jj)
                    chosen.append(jj)
            if len(chosen) >= budget:
                break
        if len(chosen) >= budget:
            break
    sel = vis[np.array(chosen, int)]
    pts = cloud[sel].copy()
    th = np.degrees(np.arccos(np.clip((pts - eye) @ d / np.linalg.norm(pts - eye, axis=1), -1, 1)))
    bins = [0, 5, 10, 15, 30, 60, 90, 180.00001]
    meta.update(
        selected=int(len(sel)),
        selected_histogram=np.histogram(th, bins)[0].tolist(),
        angle_bins_degrees=bins,
    )
    return (pts, sel, meta)
