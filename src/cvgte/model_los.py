"""RayMarchingDecoder + eye line-of-sight transmittance features (p_los).

Candidates are ordered per ray (rays x points_per_ray, sorted by distance from the eye, as produced by
surface_sampling.queries). For candidate i with camera depth residuals delta_c (surface minus candidate
camera depth, scene-scale units):
  free_c  = sigmoid((delta_c - margin) / temperature)          (camera c sees i as empty space)
  alpha_i = prod_c (1 - free_c) over observing cameras; 0 if unobserved     (carving: occluders never vote free)
  T_i     = prod_{j<i on the same ray} (1 - alpha_j)                         (transmittance from the eye)
  hit_i   = T_i * alpha_i
Three features [clamp(log T, -20)/20, alpha, hit] are appended to the point head input. New input weights
are zero-initialised so an initialised model equals the base model. Constants are fixed a priori.
"""
import torch
from torch import nn
import torch.nn.functional as F
from .model import RayMarchingDecoder, camera_project, sample_maps

LOS_MARGIN = .03
LOS_TEMPERATURE = .01
LOS_FEATURES = 3


def los_features(delta, valid, points_per_ray, margin=LOS_MARGIN, temperature=LOS_TEMPERATURE):
    b, c, q = delta.shape
    if q % points_per_ray:
        raise ValueError('candidate count is not rays x points_per_ray')
    free = torch.sigmoid((delta - margin) / temperature) * valid
    occupancy = torch.prod(1 - free, dim=1)
    alpha = torch.where(valid.any(1), occupancy, torch.zeros_like(occupancy)).clamp(0, 1 - 1e-4)
    a = alpha.view(b, q // points_per_ray, points_per_ray)
    log_keep = torch.log1p(-a)
    log_t = torch.cumsum(log_keep, -1) - log_keep  # exclusive: only nearer candidates
    hit = log_t.exp() * a
    return torch.stack([log_t.clamp(min=-20) / 20, a, hit], 1).reshape(b, LOS_FEATURES, q), dict(alpha=a, log_t=log_t, hit=hit)


class LOSRayMarchingDecoder(RayMarchingDecoder):
    def __init__(self, points_per_ray=48, **kwargs):
        super().__init__(**kwargs)
        self.points_per_ray = points_per_ray
        first = self.point_head[0]
        self.point_head[0] = nn.Conv1d(first.in_channels + LOS_FEATURES, first.out_channels, 1)

    @classmethod
    def from_base_state(cls, base_state, model_arguments, points_per_ray=48):
        model = cls(points_per_ray=points_per_ray, **model_arguments)
        state = dict(base_state)
        w = state['point_head.0.weight']
        state['point_head.0.weight'] = torch.cat([w, torch.zeros(w.shape[0], LOS_FEATURES, 1, dtype=w.dtype)], 1)
        model.load_state_dict(state)
        return model

    def forward(self, cache, use_depth=True):
        points = cache['query_xyz_m'].float()
        uv, z, valid = camera_project(points, cache['K'], cache['RT'], cache['image_hw'])
        uv = torch.nan_to_num(uv, nan=-10., posinf=10., neginf=-10.)
        sem = sample_maps(cache['semantic'].float(), uv)
        surface = sample_maps(cache['depth_m'].unsqueeze(2), uv).squeeze(-1)
        valid &= torch.isfinite(surface) & (surface > 0) & torch.isfinite(sem).all(-1)
        b, c, h, w = cache['depth_valid'].shape
        grid = (2 * uv - 1).reshape(b * c, 1, -1, 2)
        quality = F.grid_sample(cache['depth_valid'].float().reshape(b * c, 1, h, w), grid, mode='nearest', align_corners=False).reshape(b, c, -1)
        valid &= quality > .5
        delta = (surface - z) / cache['scene_scale_m'][:, None, None]
        delta = torch.where(valid, delta, torch.zeros_like(delta))
        weights = torch.sigmoid((delta + self.occlusion_epsilon) / self.occlusion_temperature) * valid
        mean = (sem * weights.unsqueeze(-1)).sum(1) / weights.sum(1).clamp_min(1e-8).unsqueeze(-1)
        maximum = (sem * weights.unsqueeze(-1)).masked_fill(~valid.unsqueeze(-1), -torch.inf).amax(1)
        maximum = torch.where(torch.isfinite(maximum), maximum, torch.zeros_like(maximum))
        depth_features = self.depth_encoder(delta).transpose(1, 2)
        los, los_detail = los_features(delta, valid, self.points_per_ray)
        features = torch.cat([mean, maximum, depth_features, los.transpose(1, 2)], -1)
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
        return {'gaze_xyz_m': gaze, 'inout_probability': learned * gate, 'learned_inout_probability': learned,
                'probabilities': probabilities, 'log_probabilities': torch.log_softmax(logits, -1),
                'uv': uv, 'delta': delta, 'valid': valid, 'reprojected_uv': gaze_uv,
                'los_hit': los_detail['hit'].reshape(b, -1)}
