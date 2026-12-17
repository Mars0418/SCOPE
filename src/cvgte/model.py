"""Trainable ray-marching decoder; geometry/features never receive gaze GT."""
import torch
from torch import nn
from torch.nn import functional as F


def camera_project(points, K, RT, image_hw):
    xyz = torch.einsum('bcij,bqj->bcqi', RT[..., :3], points) + RT[..., 3].unsqueeze(-2)
    homogeneous = torch.einsum('bcij,bcqj->bcqi', K, xyz)
    denominator = homogeneous[..., 2:3]
    denominator = torch.where(denominator.abs() < 1e-6, torch.ones_like(denominator) * 1e-6, denominator)
    uv = homogeneous[..., :2] / denominator
    h, w = image_hw[..., 0:1], image_hw[..., 1:2]
    normalized = uv / torch.cat([w, h], -1).unsqueeze(-2)
    valid = (xyz[..., 2] > 0) & (normalized >= 0).all(-1) & (normalized <= 1).all(-1)
    return normalized, xyz[..., 2], valid


def sample_maps(maps, normalized):
    b, c, f, h, w = maps.shape
    grid = (2 * normalized - 1).reshape(b * c, 1, -1, 2)
    result = F.grid_sample(maps.reshape(b * c, f, h, w), grid, align_corners=False)
    return result.reshape(b, c, f, -1).permute(0, 1, 3, 2)


def target_distribution(uv, delta, valid, pseudo_uv, pseudo_valid,
                        semantic_temperature=.01, surface_temperature=.05, roi=.2):
    """Same Eq14-17 target construction for either source of 2D supervision."""
    mask = valid & pseudo_valid.unsqueeze(-1)
    distances = (uv - pseudo_uv.unsqueeze(-2)).square().sum(-1)
    scores = (-distances / semantic_temperature).masked_fill(~mask, -1e8)
    per_view = torch.softmax(scores, -1) * mask
    per_view = per_view / per_view.sum(-1, keepdim=True).clamp_min(1e-12)
    view_ok = mask.any(-1)
    semantic = per_view.sum(1) / view_ok.sum(1, keepdim=True).clamp_min(1)
    surface_distance = delta.abs().masked_fill(~valid, 1e8).amin(1)
    candidate_valid = valid.any(1)
    surface = torch.softmax((-surface_distance / surface_temperature).masked_fill(~candidate_valid, -1e8), -1)
    region = (semantic > roi * semantic.amax(-1, keepdim=True)) & candidate_valid
    target = surface * region
    sample_valid = (view_ok.sum(1) > 0) & (target.sum(-1) > 0)
    return target / target.sum(-1, keepdim=True).clamp_min(1e-12), sample_valid


class RayMarchingDecoder(nn.Module):
    def __init__(self, semantic_dim=1024, cameras=6, depth_dim=64, hidden=256,
                 occlusion_epsilon=.05, occlusion_temperature=.15, gate_gamma=10.):
        super().__init__()
        self.cameras = cameras
        self.occlusion_epsilon = occlusion_epsilon
        self.occlusion_temperature = occlusion_temperature
        self.gate_gamma = gate_gamma
        self.depth_encoder = nn.Sequential(nn.Conv1d(cameras, depth_dim, 1), nn.ReLU(), nn.Conv1d(depth_dim, depth_dim, 1), nn.ReLU())
        self.point_head = nn.Sequential(nn.Conv1d(2 * semantic_dim + depth_dim, hidden, 1), nn.ReLU(), nn.Conv1d(hidden, hidden, 1), nn.ReLU(), nn.Conv1d(hidden, 1, 1))
        self.inout_head = nn.Sequential(nn.Linear(semantic_dim + 1, 128), nn.ReLU(), nn.Linear(128, 1))

    def forward(self, cache, use_depth=True):
        points = cache['query_xyz_m'].float()
        if 'sampled_semantic' in cache:
            # V1 compatibility: fixed pre-sampled cache. V2 uses full maps below.
            sem = cache['sampled_semantic'].float()
            uv, delta, valid = cache['uv'].float(), cache['delta'].float(), cache['valid'].bool()
            if sem.shape[:3] != valid.shape or sem.shape[1] != self.cameras:
                raise ValueError('Pre-sampled feature/visibility dimensions disagree')
            valid = valid & torch.isfinite(sem).all(-1) & torch.isfinite(delta)
            delta = torch.where(valid, delta, torch.zeros_like(delta))
        else:
            uv, z, valid = camera_project(points, cache['K'], cache['RT'], cache['image_hw'])
            uv = torch.nan_to_num(uv, nan=-10., posinf=10., neginf=-10.)
            sem = sample_maps(cache['semantic'].float(), uv)
            surface = sample_maps(cache['depth_m'].unsqueeze(2), uv).squeeze(-1)
            valid &= torch.isfinite(surface) & (surface > 0) & torch.isfinite(sem).all(-1)
            if 'depth_valid' in cache:
                b, c, h, w = cache['depth_valid'].shape
                grid = (2*uv-1).reshape(b*c,1,-1,2)
                quality = F.grid_sample(cache['depth_valid'].float().reshape(b*c,1,h,w),
                    grid, mode='nearest', align_corners=False).reshape(b,c,-1)
                valid &= quality > .5
            delta = (surface - z) / cache['scene_scale_m'][:, None, None]
            delta = torch.where(valid, delta, torch.zeros_like(delta))
        weights = torch.sigmoid((delta + self.occlusion_epsilon) / self.occlusion_temperature) if use_depth else torch.ones_like(delta)
        weights = weights * valid
        mean = (sem * weights.unsqueeze(-1)).sum(1) / weights.sum(1).clamp_min(1e-8).unsqueeze(-1)
        maximum = (sem * weights.unsqueeze(-1)).masked_fill(~valid.unsqueeze(-1), -torch.inf).amax(1)
        maximum = torch.where(torch.isfinite(maximum), maximum, torch.zeros_like(maximum))
        depth_features = self.depth_encoder(delta if use_depth else torch.zeros_like(delta)).transpose(1, 2)
        features = torch.cat([mean, maximum, depth_features], -1)
        logits = self.point_head(features.transpose(1, 2)).squeeze(1)
        candidate_valid = valid.any(1)
        if not candidate_valid.any(-1).all():
            raise ValueError('At least one sample has no valid candidate projection')
        logits = logits.masked_fill(~candidate_valid, -1e8)
        probabilities = torch.softmax(logits, -1)
        gaze = (probabilities.unsqueeze(-1) * points).sum(1)
        gaze_uv, gaze_z, _ = camera_project(gaze.unsqueeze(1), cache['K'], cache['RT'], cache['image_hw'])
        gaze_uv, gaze_z = gaze_uv.squeeze(2), gaze_z.squeeze(2)
        gamma = self.gate_gamma
        normalized_z = gaze_z / cache['scene_scale_m'][:, None].clamp_min(1e-8)
        gate = (torch.sigmoid(gamma * gaze_uv) * torch.sigmoid(gamma * (1 - gaze_uv))).prod(-1) * torch.sigmoid(gamma * normalized_z)
        in_features = torch.cat([sem, delta.unsqueeze(-1)], -1)
        per_view = (in_features * probabilities[:, None, :, None] * valid.unsqueeze(-1)).sum(2)
        learned = torch.sigmoid(self.inout_head(per_view).squeeze(-1))
        return {'gaze_xyz_m': gaze, 'inout_probability': learned * gate,
                'learned_inout_probability': learned,
                'probabilities': probabilities, 'log_probabilities': torch.log_softmax(logits, -1),
                'uv': uv, 'delta': delta, 'valid': valid, 'reprojected_uv': gaze_uv}


def self_supervised_loss(prediction, pseudo, kl_weight=10., semantic_temperature=.01,
                         surface_temperature=.05, roi=.2):
    target, sample_valid = target_distribution(prediction['uv'], prediction['delta'], prediction['valid'],
        pseudo['uv'], pseudo['location_valid'], semantic_temperature, surface_temperature, roi)
    per_sample_kl = (target * (target.clamp_min(1e-12).log() - prediction['log_probabilities'])).sum(-1)
    kl = per_sample_kl[sample_valid].mean() if sample_valid.any() else prediction['log_probabilities'].sum() * 0.
    mask = pseudo['inout_valid'].bool()
    bce = F.binary_cross_entropy(prediction['inout_probability'][mask].clamp(1e-6, 1 - 1e-6),
        pseudo['inout'][mask].float()) if mask.any() else kl * 0.
    # No source-dependent sample filtering based on GT location versus the cone.
    return kl_weight * kl + bce, {'kl': kl.detach(), 'inout_bce': bce.detach(),
        'spatial_samples': sample_valid.sum().detach(), 'inout_views': mask.sum().detach(),
        'supervised_samples': (sample_valid | mask.any(-1)).sum().detach()}
