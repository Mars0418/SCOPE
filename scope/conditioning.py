"""Initial gaze fusion and per-view head conditioning."""

import numpy as np

ETA, KAPPA, GAMMA = 0.15, 1.0, 1.0
GAT_BASIS = np.diag([-1.0, -1.0, 1.0])


def undistort_pixel(xy, view, Knew):
    import cv2

    dist = np.asarray(view["distortion"], dtype=np.float64)
    if not dist.size:
        dist = np.zeros(5)
    return cv2.undistortPoints(
        np.asarray(xy, np.float64).reshape(-1, 1, 2),
        np.asarray(view["K"], np.float64),
        dist,
        P=Knew,
    ).reshape(-1, 2)


def unit(v):
    v = np.asarray(v, dtype=np.float64)
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    if not np.all(np.isfinite(v)) or np.any(norm < 1e-10):
        raise ValueError("Nonfinite or zero direction vector")
    return v / norm


def lookat_rotation(ray):
    """Columns x,y,z: z = ray; image 'down' (camera +y) kept as vertical as possible."""
    z = unit(ray)
    up = np.array([0.0, 1.0, 0.0])
    if abs(z @ up) > 0.999:
        up = np.array([1.0, 0.0, 0.0])
    x = unit(np.cross(up, z))
    y = np.cross(z, x)
    return np.stack([x, y, z], 1)


def crop_centre_ray(view):
    """Ray (camera frame, original K) through the centre of the undistorted head box given to GaT."""
    x1, y1, x2, y2 = view["head_bbox_xyxy"]
    Korig = np.asarray(view["K"], np.float64)
    corners = np.array([[x1, y1], [x2, y1], [x1, y2], [x2, y2]], float)
    corrected = undistort_pixel(corners, view, Korig)
    cx, cy = (corrected.min(0) + corrected.max(0)) / 2
    return unit(np.linalg.inv(Korig) @ np.array([cx, cy, 1.0]))


def smooth_weights(norms, cosine, r0):
    r, c = (np.asarray(norms, float), np.asarray(cosine, float))
    if (
        r.shape != c.shape
        or not len(r)
        or (not np.isfinite(r).all())
        or (not np.isfinite(c).all())
        or np.any(r <= 0)
        or (not np.isfinite(r0))
        or (r0 <= 0)
    ):
        raise ValueError("Invalid per-view evidence; do not silently remove this sample")
    qr = r * r / (r * r + r0 * r0)
    qp = ETA + (1 - ETA) * np.exp(KAPPA * (np.clip(c, -1, 1) - 1))
    w = (qr * qp) ** GAMMA
    return (w / w.sum(), qr, qp)


def fuse_views(views, gat, head, RT, eye, norms, r0):
    ids = np.flatnonzero(head)
    if len(ids) != len(gat) or len(ids) != len(norms):
        raise ValueError("head/GaT/raw view order mismatch")
    directions, cosine = ([], [])
    for j, i in enumerate(ids):
        R, t = (RT[i, :, :3], RT[i, :, 3])
        g = unit(R.T @ lookat_rotation(crop_centre_ray(views[i])) @ GAT_BASIS @ unit(gat[j]))
        directions.append(g)
        cosine.append(float(g @ unit(-R.T @ t - eye)))
    alpha, qr, qp = smooth_weights(norms, cosine, r0)
    vector = (alpha[:, None] * directions).sum(0)
    cancellation = np.linalg.norm(vector) < 1e-08
    g = unit(directions[int(np.argmax(alpha))] if cancellation else vector)
    detail = [
        dict(
            camera_index=int(i),
            psi_deg=float(np.degrees(np.arccos(np.clip(cosine[j], -1, 1)))),
            raw_norm=float(norms[j]),
            q_norm=float(qr[j]),
            q_angle=float(qp[j]),
            alpha=float(alpha[j]),
            direction_world=directions[j].tolist(),
        )
        for j, i in enumerate(ids)
    ]
    return (g, detail, bool(cancellation))


def local_frame(direction, RT):
    g = np.asarray(direction, float)
    g /= np.linalg.norm(g)
    ups = -np.asarray(RT, float)[:, 1, :3]
    up = ups.mean(0)
    up = up - g * np.dot(up, g)
    if np.linalg.norm(up) < 1e-06:
        alternatives = ups - (ups @ g)[:, None] * g
        up = alternatives[np.argmax(np.linalg.norm(alternatives, axis=1))]
    if np.linalg.norm(up) < 1e-06:
        raise ValueError("degenerate camera-relative frame")
    up /= np.linalg.norm(up)
    right = np.cross(g, up)
    right /= np.linalg.norm(right)
    up = np.cross(right, g)
    return np.stack([right, up, g], axis=-1).astype(np.float32)


def head_condition(row, eye, direction, RT, views):
    frame = local_frame(direction, RT)
    uv = np.zeros((6, 9, 2), np.float32)
    pv = np.zeros((6, 9), bool)
    head = np.zeros(6, bool)
    meta = np.zeros((6, 10), np.float32)
    evidence = {x["camera_index"]: x for x in views}
    for i, view in enumerate(row["views"]):
        box = view.get("head_bbox_xyxy")
        if box is not None:
            lo, hi = (np.asarray(box[:2]), np.asarray(box[2:]))
            grid = (np.arange(3) + 0.5) / 3
            x, y = np.meshgrid(
                lo[0] + grid[None, :] * (hi[0] - lo[0]), lo[1] + grid * (hi[1] - lo[1])
            )
            raw = np.stack([x.ravel(), y.ravel()], -1)
            uv[i] = undistort_pixel(raw, view, np.asarray(view["K"], float)) / [
                view["width"],
                view["height"],
            ]
            pv[i] = np.isfinite(uv[i]).all(-1) & (uv[i] >= 0).all(-1) & (uv[i] <= 1).all(-1)
            head[i] = pv[i].any()
            meta[i, 6:8] = (hi - lo) / [view["width"], view["height"]]
        meta[i, 8] = head[i]
        if i in evidence:
            r = evidence[i]
            meta[i, :3] = np.asarray(r["direction_world"]) @ frame
            meta[i, 3:6] = [np.log1p(r["raw_norm"]), r["q_norm"], r["q_angle"]]
            meta[i, 9] = 1
    return dict(
        eye_xyz=eye,
        local_frame=frame,
        head_uv=np.nan_to_num(uv),
        head_point_valid=pv,
        head_valid=head,
        head_metadata=meta,
    )
