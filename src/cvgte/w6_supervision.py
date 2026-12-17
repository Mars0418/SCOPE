"""W6 loss: 3D soft candidate labels. No GT/ROI/surface preference in inputs."""
import torch
from torch.nn import functional as F
SIGMA_FRACTION = .05
KL_WEIGHT = 10.

@torch.no_grad()
def target_3d(points, candidate_valid, target, target_valid, scale, sigma_fraction=SIGMA_FRACTION):
    if sigma_fraction <= 0:
        raise ValueError("sigma_fraction must be positive")
    if not torch.isfinite(scale).all() or not (scale > 0).all():
        raise ValueError("scene scale must be finite and positive")
    mask = candidate_valid.bool() & torch.isfinite(points).all(-1)
    good = target_valid.bool() & torch.isfinite(target).all(-1) & mask.any(-1)
    # Double precision and subtract nearest energy: finite even when GT is outside support.
    safe_target = torch.where(good[:, None], target, torch.zeros_like(target))
    delta = (points.double() - safe_target[:, None].double()) / scale.double()[:, None, None]
    d2 = delta.square().sum(-1)
    energy = d2 / (2 * sigma_fraction ** 2)
    energy = energy.masked_fill(~mask, torch.inf)
    minimum = energy.amin(-1, keepdim=True)
    minimum = torch.where(torch.isfinite(minimum), minimum, torch.zeros_like(minimum))
    logits = -(energy - minimum)
    logits = logits.masked_fill(~mask, -1e30)
    q = torch.softmax(logits, -1) * mask * good[:, None]
    q = q / q.sum(-1, keepdim=True).clamp_min(1e-30)
    return q.to(points.dtype), good

def distribution_loss(prediction, labels, cache, kl_weight=KL_WEIGHT, sigma_fraction=SIGMA_FRACTION):
    q, good = target_3d(cache["query_xyz_m"], prediction["valid"].any(1),
        labels["target_xyz"], labels["target_valid"], cache["scene_scale_m"], sigma_fraction)
    terms = (q * (q.clamp_min(1e-30).log() - prediction["log_probabilities"])).sum(-1)
    kl = terms[good].mean() if good.any() else prediction["log_probabilities"].sum() * 0.
    mask = labels["inout_valid"].bool()
    bce = F.binary_cross_entropy(prediction["inout_probability"][mask].clamp(1e-6, 1-1e-6),
        labels["inout"][mask].float()) if mask.any() else kl * 0.
    return kl_weight * kl + bce, dict(kl=kl.detach(), inout_bce=bce.detach(),
        spatial_samples=good.sum(), inout_views=mask.sum(),
        supervised_samples=(good | mask.any(-1)).sum(), target_distribution=q)

def run_epoch(model, dataset, indices, device, config, optimizer=None):
    model.train(optimizer is not None)
    batch_size = config["optimizer"]["batch_size"]
    total = dict(kl_sum=0., bce_sum=0., spatial_samples=0, inout_views=0,
                 supervised_samples=0, samples=0, skipped_batches=0)
    for off in range(0, len(indices), batch_size):
        idx = indices[off:off+batch_size]
        cache, labels, _ = dataset.batch(idx, device)
        with torch.set_grad_enabled(optimizer is not None):
            prediction = model(cache)
            loss, detail = distribution_loss(prediction, labels, cache)
            if not torch.isfinite(loss): raise RuntimeError("nonfinite W6 loss")
            ns, nv = int(detail["spatial_samples"]), int(detail["inout_views"])
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                if int(detail["supervised_samples"]):
                    loss.backward()
                    if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                        raise RuntimeError("nonfinite W6 gradient")
                    optimizer.step()
                else: total["skipped_batches"] += 1
        total["kl_sum"] += float(detail["kl"]) * ns
        total["bce_sum"] += float(detail["inout_bce"]) * nv
        for k in ("spatial_samples", "inout_views", "supervised_samples"):
            total[k] += int(detail[k])
        total["samples"] += len(idx)
    total["kl"] = total.pop("kl_sum") / max(total["spatial_samples"], 1)
    total["inout_bce"] = total.pop("bce_sum") / max(total["inout_views"], 1)
    total["loss"] = KL_WEIGHT * total["kl"] + total["inout_bce"]
    return total
