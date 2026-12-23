"""Project world points and sample spatial feature maps."""

import torch
from torch.nn import functional as F


def camera_project(points, K, RT, image_hw):
    xyz = torch.einsum("bcij,bqj->bcqi", RT[..., :3], points) + RT[..., 3].unsqueeze(-2)
    homogeneous = torch.einsum("bcij,bcqj->bcqi", K, xyz)
    denominator = homogeneous[..., 2:3]
    denominator = torch.where(
        denominator.abs() < 1e-06, torch.ones_like(denominator) * 1e-06, denominator
    )
    uv = homogeneous[..., :2] / denominator
    h, w = (image_hw[..., 0:1], image_hw[..., 1:2])
    normalized = uv / torch.cat([w, h], -1).unsqueeze(-2)
    valid = (xyz[..., 2] > 0) & (normalized >= 0).all(-1) & (normalized <= 1).all(-1)
    return (normalized, xyz[..., 2], valid)


def sample_maps(maps, uv):
    b, v, f, h, w = maps.shape
    if maps.requires_grad:
        x = uv[..., 0].float() * w - 0.5
        y = uv[..., 1].float() * h - 0.5
        x = x.clamp(-100 * w, 100 * w)
        y = y.clamp(-100 * h, 100 * h)
        x0 = x.floor()
        y0 = y.floor()
        dx = x - x0
        dy = y - y0
        flat = maps.float().reshape(b * v, f, h * w)
        result = maps.new_zeros((b * v, f, uv.shape[-2]), dtype=torch.float32)
        for ox, oy, weight in (
            (0, 0, (1 - dx) * (1 - dy)),
            (1, 0, dx * (1 - dy)),
            (0, 1, (1 - dx) * dy),
            (1, 1, dx * dy),
        ):
            ix = x0.long() + ox
            iy = y0.long() + oy
            inside = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
            index = (
                (iy.clamp(0, h - 1) * w + ix.clamp(0, w - 1))
                .reshape(b * v, 1, -1)
                .expand(-1, f, -1)
            )
            gathered = torch.gather(flat, 2, index)
            result = result + gathered * (weight * inside).reshape(b * v, 1, -1)
        return result.transpose(-1, -2).reshape(b, v, -1, f)
    grid = (uv.float() * 2 - 1).clamp(-100, 100).reshape(b * v, -1, 1, 2)
    result = F.grid_sample(
        maps.float().reshape(b * v, f, h, w),
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=False,
    )
    return result.squeeze(-1).transpose(-1, -2).reshape(b, v, -1, f)
