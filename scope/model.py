"""Score scene surfaces and decode a 3D gaze target."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .attention import InteractionScorer, absolute_fusion, masked_softmax
from .geometry.projection import camera_project, sample_maps

SA = dict(heads=4, ff=256)


def encoder(layers, d):
    if layers == 0:
        return None
    layer = nn.TransformerEncoderLayer(
        d, SA["heads"], SA["ff"], dropout=0.0, activation="gelu", batch_first=True, norm_first=True
    )
    return nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)


class SCOPE(InteractionScorer):
    """Score surface candidates and decode the probability-weighted 3D target."""

    def __init__(self):
        super().__init__(rounds=2, occlusion=True, absolute=True, cone=True)
        self.pre_sa = encoder(2, self.dimension)
        self.post_sa = encoder(1, self.dimension)

    def forward(self, cache):
        points = cache["query_xyz_m"].float()
        mask = cache["query_mask"].bool()
        if not mask.any(-1).all():
            raise ValueError("empty candidates require abstention")
        sem = cache["semantic"].float()
        B, V, C, H, W = sem.shape
        N = points.shape[1]
        D = self.dimension
        maps = self.semantic_projection(sem.reshape(B * V, C, H, W)).reshape(B, V, D, H, W)
        uv, z, valid = camera_project(points, cache["K"], cache["RT"], cache["image_hw"])
        uv = torch.nan_to_num(uv, nan=-10.0, posinf=10.0, neginf=-10.0)
        valid = valid & mask[:, None, :]
        features = sample_maps(maps, uv)
        valid = valid & torch.isfinite(features).all(-1)
        features = torch.nan_to_num(features) * valid[..., None]
        hv = cache["head_valid"].bool()
        hpatch = torch.nan_to_num(sample_maps(maps, cache["head_uv"].float()))
        hpv = cache["head_point_valid"].bool()
        h = (hpatch * hpv[..., None]).sum(2) / hpv.sum(2).clamp_min(1)[..., None]
        h = self.head_norm(h + self.head_meta(cache["head_metadata"].float()))
        h = torch.where(hv[..., None], h, self.missing_head[None, None, :])
        beta = masked_softmax(self.head_score(h).squeeze(-1), hv, dim=1)
        person = (h * beta[..., None]).sum(1)
        person = torch.where(hv.any(1)[:, None], person, self.missing_head[None, :])
        frame = cache["local_frame"].float()
        eye = cache["eye_xyz"].float()
        scale = cache["scene_scale_m"].float().clamp_min(1e-08)
        rel = torch.einsum("bnj,bjk->bnk", points - eye[:, None, :], frame) / scale[:, None, None]
        radius = torch.linalg.vector_norm(rel, dim=-1).clamp_min(1e-08)
        direction = rel / radius[..., None]
        angles = torch.stack(
            [torch.atan2(rel[..., 0], rel[..., 2]), torch.atan2(rel[..., 1], rel[..., 2])], -1
        )
        geom = torch.cat([rel, direction, torch.log1p(radius)[..., None], angles], -1)
        query = self.query_norm(self.candidate_geometry(geom) + person[:, None, :])
        RT = cache["RT"].float()
        centers = -torch.einsum("bvji,bvj->bvi", RT[..., :3], RT[..., 3])
        observation = F.normalize(points[:, None, :, :] - centers[:, :, None, :], dim=-1, eps=1e-08)
        observation = torch.einsum("bvnj,bjk->bvnk", observation, frame)
        cam_forward = torch.einsum("bvj,bjk->bvk", RT[:, :, 2, :3], frame)[:, :, None, :].expand(
            -1, -1, N, -1
        )
        view_geo = torch.cat([uv, observation, cam_forward], -1)
        view_geo_emb = self.view_geometry(view_geo)
        tokens = self.view_norm(features + view_geo_emb + self.head_context(h)[:, :, None, :])
        dh = D // self.heads
        Q = self.q(query).reshape(B, N, self.heads, dh)
        K = self.k(tokens).reshape(B, V, N, self.heads, dh).permute(0, 2, 3, 1, 4)
        value = self.v(tokens).reshape(B, V, N, self.heads, dh).permute(0, 2, 3, 1, 4)
        logits = (Q[:, :, :, None, :] * K).sum(-1) / math.sqrt(dh)
        projected = valid
        surface = sample_maps(cache["depth_m"].float()[:, :, None], uv).squeeze(-1)
        b, v, hh, ww = cache["depth_valid"].shape
        quality = F.grid_sample(
            cache["depth_valid"].float().reshape(b * v, 1, hh, ww),
            (2 * uv - 1).reshape(b * v, 1, -1, 2),
            mode="nearest",
            align_corners=False,
        ).reshape(b, v, -1)
        trustworthy = valid & (quality > 0.5) & torch.isfinite(surface) & (surface > 0)
        residual = torch.where(
            trustworthy, (z - surface) / scale[:, None, None], torch.zeros_like(z)
        )
        projected = valid
        seen = ~trustworthy | (residual <= 0.03)
        valid = valid & seen
        visibility = valid.float()
        amask = valid.permute(0, 2, 1)[:, :, None, :].expand(-1, -1, self.heads, -1)
        weights = masked_softmax(logits, amask, -1)
        fused = (weights[..., None] * value).sum(-2).reshape(B, N, D)
        fused, confidence, visual_residual = absolute_fusion(
            query, self.attention_output(fused), visibility, weights, self.fused_norm, True
        )
        supported = projected.any(1)
        if not supported.any(-1).all():
            raise ValueError("no RGB projection support; abstain")
        fused = self.pre_sa(fused, src_key_padding_mask=~supported)
        d0 = F.normalize(
            torch.einsum("bj,bjk->bk", cache["direction_world"].float(), frame), dim=-1
        )
        gaze_token = self.gaze_norm(person + self.direction_embedding(d0))
        current = d0
        for block in self.blocks[: self.rounds]:
            centre = current
            gaze_token, fused, _ = block(gaze_token, fused, geom, direction, centre, supported)
            current = F.normalize(d0 + self.direction_head(gaze_token), dim=-1, eps=1e-08)
        fused = self.post_sa(fused, src_key_padding_mask=~supported)
        auxiliary = F.normalize(torch.einsum("bj,bkj->bk", current, frame), dim=-1, eps=1e-08)
        score = self.point_head(fused).squeeze(-1).masked_fill(~supported, -100000000.0)
        logp = torch.log_softmax(score, -1)
        p = logp.exp() * supported
        gaze = (p[..., None] * points).sum(1)
        out_uv, out_z, _ = camera_project(gaze[:, None], cache["K"], cache["RT"], cache["image_hw"])
        out_uv, out_z = (out_uv.squeeze(2), out_z.squeeze(2))
        gate = (
            torch.sigmoid(self.gate_gamma * out_uv) * torch.sigmoid(self.gate_gamma * (1 - out_uv))
        ).prod(-1)
        gate = gate * torch.sigmoid(self.gate_gamma * out_z / scale[:, None])
        mass = (p[:, None, :] * valid).sum(-1)
        scene_weight = visibility
        scene_summary = (
            tokens * p[:, None, :, None] * valid[..., None] * scene_weight[..., None]
        ).sum(2)
        learned = (
            self.inout_head(torch.cat([scene_summary, h, mass[..., None]], -1))
            .squeeze(-1)
            .sigmoid()
        )
        return dict(
            probabilities=p,
            log_probabilities=logp,
            valid=valid,
            uv=uv,
            gaze_xyz_m=gaze,
            reprojected_uv=out_uv,
            learned_inout_probability=learned,
            inout_probability=learned * gate,
            auxiliary_direction=auxiliary,
            gaze_direction=F.normalize(gaze - eye, dim=-1, eps=1e-08),
        )
