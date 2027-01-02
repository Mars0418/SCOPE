"""Reconstruct calibrated RGB views with a supplied Pi3X model on CUDA."""

import numpy as np

from .multiview import align_native


def reconstruct(model, images, K, poses):
    import torch
    from pi3.utils.geometry import depth_normal_edge

    imgs = torch.from_numpy(images.astype(np.float32) / 255).permute(0, 3, 1, 2)[None].cuda()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        output = model(
            imgs=imgs,
            intrinsics=torch.as_tensor(K, dtype=torch.float32, device="cuda")[None],
            poses=torch.as_tensor(poses, dtype=torch.float32, device="cuda")[None],
        )
        conf = torch.sigmoid(output["conf"][..., 0])
        valid = conf > 0.1
        valid &= ~depth_normal_edge(output["local_points"], rtol=0.03, mask=valid)
    native = output["points"].detach().float().cpu().numpy()[0]
    cameras = output["camera_poses"].detach().float().cpu().numpy()[0]
    points, alignment = align_native(native, cameras, poses)
    return dict(points=points, valid=valid.detach().cpu().numpy()[0], alignment=alignment)
