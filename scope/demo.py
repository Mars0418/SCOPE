"""Inspect 3D gaze predictions on prepared frames or synthetic scenes."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .model import SCOPE
from .weights import INDEX, load_pretrained


def synthetic(views=2, case=0):
    """Generate one reproducible toy scene for a given camera count."""
    rng = torch.Generator().manual_seed(42 + case)
    candidates = 400
    points = torch.stack(
        (
            torch.linspace(-0.3, 0.3, candidates),
            torch.rand(candidates, generator=rng) * 0.5 - 0.25,
            torch.rand(candidates, generator=rng) * 0.5 + 1.4,
        ),
        dim=-1,
    )
    pose = torch.eye(4)[:3].repeat(views, 1, 1)
    pose[:, 0, 3] = torch.linspace(-0.2, 0.2, views) if views > 1 else 0
    points[:100] *= 0.75
    points[:100, 0] += case * 0.1 - 0.15
    intrinsic = torch.tensor([[12.0, 0.0, 8.0], [0.0, 12.0, 8.0], [0.0, 0.0, 1.0]])
    return dict(
        query_xyz_m=points,
        query_mask=torch.ones(candidates, dtype=torch.bool),
        K=intrinsic.repeat(views, 1, 1),
        RT=pose,
        image_hw=torch.full((views, 2), 16.0),
        semantic=torch.randn(views, 1152, 4, 4, generator=rng),
        depth_m=torch.full((views, 16, 16), 2.0),
        depth_valid=torch.ones(views, 16, 16, dtype=torch.bool),
        eye_xyz=torch.zeros(3),
        scene_scale_m=torch.tensor(2.0),
        local_frame=torch.eye(3),
        direction_world=torch.tensor([0.0, 0.0, 1.0]),
        head_uv=torch.full((views, 9, 2), 0.5),
        head_point_valid=torch.ones(views, 9, dtype=torch.bool),
        head_valid=torch.ones(views, dtype=torch.bool),
        head_metadata=torch.zeros(views, 10),
    )


def gallery(key, directory=None, weights="checkpoints", limit=4):
    import matplotlib.pyplot as plt

    """Plot one score distribution per scene, using trained weights only with real inputs."""
    if limit < 1:
        raise ValueError("limit must be positive")
    if directory is None:
        torch.manual_seed(42)
        views = {"mvgt": 6, "egobody-to-mvgt": 6, "egobody": 3, "gfie": 1}[INDEX[key]["dataset"]]
        frames = [(f"Scene {i + 1}", synthetic(views, i % 4)) for i in range(limit)]
        model = SCOPE().eval()
        title = f"Synthetic inputs · {views} views · random weights"
    else:
        frames = []
        paths = directory if isinstance(directory, list) else sorted(Path(directory).glob("*.npz"))
        for path in paths[:limit]:
            with np.load(path, allow_pickle=False) as frame:
                frames.append((path.stem, {k: torch.as_tensor(frame[k]) for k in frame.files}))
        if not frames:
            raise ValueError("Expected prepared .npz frames in the selected folder")
        model = load_pretrained(key, weights)
        title = key
    rows = (len(frames) + 1) // 2
    fig = plt.figure(figsize=(12, 4 * rows), layout="constrained")
    fig.suptitle(title)
    for i, (name, x) in enumerate(frames):
        ax = fig.add_subplot(rows, 2, i + 1, projection="3d")
        with torch.inference_mode():
            y = model({k: v[None] for k, v in x.items()})
        m = x["query_mask"].bool()
        xyz = x["query_xyz_m"][m].numpy()
        eye, pred = x["eye_xyz"].numpy(), y["gaze_xyz_m"][0].numpy()
        ax.scatter(*xyz.T, c=y["probabilities"][0][m].numpy(), cmap="viridis", s=9, alpha=0.7)
        ax.plot(*np.stack([eye, pred]).T, color="#db542b", linewidth=1.5)
        ax.scatter(*eye, color="#122444", label="Eye")
        ax.scatter(*pred, color="#db542b", marker="*", s=130, label="Prediction")
        ax.set_box_aspect(np.maximum(np.ptp(np.vstack([xyz, eye]), axis=0), 0.001))
        ax.set(title=name, xlabel="X", ylabel="Y", zlabel="Z")
        if i == 0:
            ax.legend()
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--key", choices=INDEX, default="gfie-official-42")
    p.add_argument("--frames", type=Path)
    p.add_argument("--weights", default="checkpoints")
    p.add_argument("--output", default="gallery.png")
    p.add_argument("--limit", type=int, default=4)
    a = p.parse_args()
    gallery(a.key, a.frames, a.weights, a.limit).savefig(a.output, dpi=160)
