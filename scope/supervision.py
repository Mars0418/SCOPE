"""Candidate distributions, direction supervision and in/out classification."""

import torch
from torch.nn import functional as F


@torch.no_grad()
def target_3d(points, candidate_valid, target, target_valid, scale, sigma_fraction=0.05):
    if sigma_fraction <= 0:
        raise ValueError("sigma_fraction must be positive")
    if not torch.isfinite(scale).all() or not (scale > 0).all():
        raise ValueError("scene scale must be finite and positive")
    mask = candidate_valid.bool() & torch.isfinite(points).all(-1)
    good = target_valid.bool() & torch.isfinite(target).all(-1) & mask.any(-1)
    safe_target = torch.where(good[:, None], target, torch.zeros_like(target))
    delta = (points.double() - safe_target[:, None].double()) / scale.double()[:, None, None]
    d2 = delta.square().sum(-1)
    energy = d2 / (2 * sigma_fraction**2)
    energy = energy.masked_fill(~mask, torch.inf)
    minimum = energy.amin(-1, keepdim=True)
    minimum = torch.where(torch.isfinite(minimum), minimum, torch.zeros_like(minimum))
    logits = -(energy - minimum)
    logits = logits.masked_fill(~mask, -1e30)
    q = torch.softmax(logits, -1) * mask * good[:, None]
    q = q / q.sum(-1, keepdim=True).clamp_min(1e-30)
    return (q.to(points.dtype), good)


@torch.no_grad()
def targets(labels, cache):
    return target_3d(
        cache["query_xyz_m"],
        cache["query_mask"],
        labels["target_xyz"],
        labels["common_localization"].bool() & labels["target_valid"].bool(),
        cache["scene_scale_m"],
        0.05,
    )


def make_loss(w_bce):

    def loss(prediction, labels, cache, direction_weight):
        q, good = targets(labels, cache)
        each = (q * (q.clamp_min(1e-30).log() - prediction["log_probabilities"])).sum(-1)
        zero = prediction["log_probabilities"].sum() * 0.0
        kl = each[good].mean() if good.any() else zero
        gt = F.normalize(labels["target_xyz"] - cache["eye_xyz"], dim=-1, eps=1e-08)
        directional = 1 - (prediction["auxiliary_direction"] * gt).sum(-1).clamp(-1, 1)
        direction = directional[good].mean() if good.any() else zero
        mask = labels["inout_valid"].bool()
        bce = (
            F.binary_cross_entropy(
                prediction["inout_probability"][mask].clamp(1e-06, 1 - 1e-06),
                labels["inout"][mask].float(),
            )
            if mask.any()
            else zero
        )
        value = (
            10.0 * kl + direction_weight * direction
            if w_bce == 0
            else 10.0 * kl + w_bce * bce + direction_weight * direction
        )
        return (
            value,
            dict(
                kl=kl.detach(),
                direction=direction.detach(),
                inout_bce=bce.detach(),
                spatial_samples=int(good.sum()),
                inout_views=int(mask.sum()),
                supervised_samples=int((good | mask.any(-1)).sum()),
            ),
        )

    return loss
