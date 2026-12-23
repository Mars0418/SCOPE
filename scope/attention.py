"""Person, view and candidate attention with an angular prior."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def masked_softmax(logits, mask, dim):
    weights = torch.softmax(logits.masked_fill(~mask, -10000.0), dim=dim) * mask
    return weights / weights.sum(dim, keepdim=True).clamp_min(1e-12)


def soft_cone(directions, current):
    """Weight candidates by angular distance from the current gaze direction."""
    current = current[:, None, :].expand_as(directions)
    cosine = (directions * current).sum(-1).clamp(-1, 1)
    sine = torch.linalg.vector_norm(torch.cross(directions, current, dim=-1), dim=-1)
    # Padding may coincide with the eye. atan2(0, 0) has an undefined gradient
    # even when the corresponding attention weight is masked out.
    cosine = torch.where((sine == 0) & (cosine == 0), torch.ones_like(cosine), cosine)
    theta = torch.atan2(sine, cosine)
    return 0.02 + 0.98 * torch.exp(-0.5 * (theta / math.radians(15.0)) ** 2)


def absolute_fusion(query, visual, visibility, weights, norm, enabled=True):
    confidence = (weights * visibility.permute(0, 2, 1)[:, :, None, :]).sum(-1).mean(-1)
    residual = visual * (confidence[..., None] if enabled else 1.0)
    return (norm(query + residual), confidence, residual)


class PersonViewScorer(nn.Module):
    def __init__(self, semantic_dim=1152, dimension=128, heads=4, gate_gamma=10.0):
        super().__init__()
        if dimension % heads:
            raise ValueError("dimension/heads mismatch")
        self.dimension, self.heads, self.gate_gamma = (dimension, heads, gate_gamma)
        self.semantic_projection = nn.Conv2d(semantic_dim, dimension, 1)
        self.head_meta = nn.Sequential(
            nn.Linear(10, dimension), nn.GELU(), nn.Linear(dimension, dimension)
        )
        self.head_norm = nn.LayerNorm(dimension)
        self.missing_head = nn.Parameter(torch.zeros(dimension))
        self.head_score = nn.Linear(dimension, 1)
        self.head_context = nn.Linear(dimension, dimension)
        self.view_geometry = nn.Sequential(
            nn.Linear(8, dimension), nn.GELU(), nn.Linear(dimension, dimension)
        )
        self.view_norm = nn.LayerNorm(dimension)
        self.candidate_geometry = nn.Sequential(
            nn.Linear(9, dimension), nn.GELU(), nn.Linear(dimension, dimension)
        )
        self.query_norm = nn.LayerNorm(dimension)
        self.q = nn.Linear(dimension, dimension)
        self.k = nn.Linear(dimension, dimension)
        self.v = nn.Linear(dimension, dimension)
        self.attention_output = nn.Linear(dimension, dimension)
        self.fused_norm = nn.LayerNorm(dimension)
        self.point_head = nn.Sequential(
            nn.Linear(dimension, dimension), nn.GELU(), nn.Linear(dimension, 1)
        )
        self.inout_head = nn.Sequential(
            nn.Linear(2 * dimension + 1, 128), nn.GELU(), nn.Linear(128, 1)
        )


class InteractionBlock(nn.Module):
    def __init__(self, dimension=128, heads=4, cone=False):
        super().__init__()
        self.heads = heads
        self.dimension = dimension
        self.cone = cone
        self.q = nn.Linear(dimension, dimension)
        self.k = nn.Linear(dimension, dimension)
        self.v = nn.Linear(dimension, dimension)
        self.output = nn.Linear(dimension, dimension)
        self.query_norm = nn.LayerNorm(dimension)
        self.feedforward = nn.Sequential(
            nn.Linear(dimension, 2 * dimension), nn.GELU(), nn.Linear(2 * dimension, dimension)
        )
        self.ff_norm = nn.LayerNorm(dimension)
        self.reverse_gate = nn.Linear(2 * dimension + 9, dimension)
        self.reverse_value = nn.Sequential(
            nn.Linear(2 * dimension + 9, dimension), nn.GELU(), nn.Linear(dimension, dimension)
        )
        self.reverse_scale = nn.Parameter(torch.tensor(0.1))
        self.angular_strength = nn.Parameter(torch.tensor(0.0))

    def forward(self, q, points, geometry, directions, current, mask):
        B, N, D = points.shape
        dh = D // self.heads
        query = self.q(q).reshape(B, self.heads, dh)
        key = self.k(points).reshape(B, N, self.heads, dh).transpose(1, 2)
        value = self.v(points).reshape(B, N, self.heads, dh).transpose(1, 2)
        score = (query[:, :, None, :] * key).sum(-1) / math.sqrt(dh)
        if self.cone:
            score = (
                score
                + F.softplus(self.angular_strength)
                * soft_cone(directions, current)[:, None, :].log()
            )
        else:
            angle_cost = 1 - (directions * current[:, None, :]).sum(-1).clamp(-1, 1)
            score = score - F.softplus(self.angular_strength) * angle_cost[:, None, :]
        weights = masked_softmax(score, mask[:, None, :].expand(-1, self.heads, -1), -1)
        update = (weights[..., None] * value).sum(-2).reshape(B, D)
        q = self.query_norm(q + self.output(update))
        q = self.ff_norm(q + self.feedforward(q))
        context = torch.cat([points, q[:, None, :].expand(-1, N, -1), geometry], -1)
        update = torch.sigmoid(self.reverse_gate(context)) * self.reverse_value(context)
        points = points + self.reverse_scale * update * mask[..., None]
        return (q, points, weights.mean(1))


class InteractionScorer(PersonViewScorer):
    def __init__(
        self,
        rounds=2,
        occlusion=True,
        semantic_dim=1152,
        dimension=128,
        heads=4,
        gate_gamma=10.0,
        absolute=True,
        cone=False,
    ):
        super().__init__(semantic_dim, dimension, heads, gate_gamma)
        self.rounds = rounds
        self.occlusion = occlusion
        self.absolute = absolute
        self.cone = cone
        self.direction_embedding = nn.Sequential(
            nn.Linear(3, dimension), nn.GELU(), nn.Linear(dimension, dimension)
        )
        self.gaze_norm = nn.LayerNorm(dimension)
        self.blocks = nn.ModuleList([InteractionBlock(dimension, heads, cone) for _ in range(2)])
        self.direction_head = nn.Linear(dimension, 3)
        nn.init.zeros_(self.direction_head.weight)
        nn.init.zeros_(self.direction_head.bias)
