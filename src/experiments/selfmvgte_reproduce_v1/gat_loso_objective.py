"""Paper Eq.17 evaluated stably inside ROI; frozen reference stays unchanged."""
import torch
from torch.nn import functional as F


def target_distribution(uv, delta, valid, pseudo_uv, pseudo_valid,
                        semantic_temperature=.01, surface_temperature=.05, roi=.2):
    mask = valid & pseudo_valid.unsqueeze(-1)
    distances = (uv - pseudo_uv.unsqueeze(-2)).square().sum(-1)
    scores = (-distances / semantic_temperature).masked_fill(~mask, -1e8)
    per_view = scores.softmax(-1) * mask
    per_view = per_view / per_view.sum(-1, keepdim=True).clamp_min(1e-12)
    view_ok = mask.any(-1)
    semantic = per_view.sum(1) / view_ok.sum(1, keepdim=True).clamp_min(1)
    region = (semantic > roi * semantic.amax(-1, keepdim=True)) & valid.any(1)
    good = region.any(-1)
    surface_distance = delta.abs().masked_fill(~valid, 1e8).amin(1)
    # The all-point softmax denominator cancels when Eq.17 renormalizes ROI.
    # Restrict logits first, so small ROI mass cannot underflow or be replaced
    # by an arbitrary denominator floor. Empty ROIs still receive no KL loss.
    logits = (-surface_distance / surface_temperature).masked_fill(~region, -torch.inf)
    logits = torch.where(good[:, None], logits, torch.zeros_like(logits))
    target = logits.softmax(-1) * region
    return target, good


def loss(p, x, y, mode):
    assert mode == 'pseudo', 'This reproduction uses pseudo supervision only'
    q, good = target_distribution(p['uv'], p['delta'], p['valid'], y['pseudo_uv'], y['pseudo_location_valid'])
    each = (q * (q.clamp_min(1e-12).log() - p['log_probabilities'])).sum(-1)
    kl = each[good].mean() if good.any() else p['log_probabilities'].sum() * 0
    mask = y['pseudo_inout_valid'].bool()
    bce = F.binary_cross_entropy(p['inout_probability'][mask].clamp(1e-6, 1 - 1e-6),
                                 y['pseudo_inout'][mask].float()) if mask.any() else kl * 0
    return 10 * kl + bce, dict(kl=float(kl.detach()), inout_bce=float(bce.detach()),
        spatial_samples=int(good.sum()), inout_views=int(mask.sum()),
        supervised_samples=int((good | mask.any(-1)).sum()))
