"""Dataset axes; one person token; concatenated visible-view candidate appearance.

All lengths are centimetres. RT maps dataset coordinates to camera coordinates.
No W1 weights, gaze-defined coordinate frame, angular attention prior, FiLM,
candidate self-attention, or trainable candidate coordinates are used.
Input GaT vectors are corrected to dataset axes WITHOUT length normalization.
"""
import torch
from torch import nn
from torch.nn import functional as F
from .config import ModelConfig

def mlp(i, hidden, o):
    return nn.Sequential(nn.Linear(i, hidden), nn.GELU(), nn.Linear(hidden, o))

def unit(x):
    return F.normalize(x, dim=-1, eps=1e-8)

def sample(maps, uv, mode="bilinear"):
    b, v, c, h, w = maps.shape
    clean = torch.nan_to_num(uv, nan=-2., posinf=2., neginf=-2.)
    grid = (2 * clean - 1).reshape(b*v, 1, -1, 2)
    y = F.grid_sample(maps.reshape(b*v, c, h, w), grid, mode=mode, align_corners=False)
    return y.reshape(b, v, c, -1).permute(0, 1, 3, 2)

def project(points, K, RT, image_hw):
    cam = torch.einsum("bvij,bnj->bvni", RT[..., :3], points) + RT[..., 3].unsqueeze(2)
    pix = torch.einsum("bvij,bvnj->bvni", K, cam)
    den = pix[..., 2:3]
    den = torch.where(den.abs() < 1e-8, torch.full_like(den, 1e-8), den)
    uv = pix[..., :2] / den / image_hw.flip(-1).unsqueeze(2)
    ok = (cam[..., 2] > 0) & torch.isfinite(uv).all(-1) & (uv >= 0).all(-1) & (uv <= 1).all(-1)
    return uv, cam[..., 2], ok

def correct_gat_vectors(raw, crop_to_camera, RT):
    """Pure rotations, retaining the raw magnitude; no W1 or gaze-local frame."""
    camera = torch.einsum("bvij,bvj->bvi", crop_to_camera, raw)
    return torch.einsum("bvji,bvj->bvi", RT[..., :3], camera)

class PersonEncoder(nn.Module):
    # raw GaT3, relative camera centre3, camera rotation9, bbox4, flags3.
    METADATA_DIM = 22
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.appearance = nn.Linear(config.semantic_dim, config.appearance_dim)
        width = config.max_views * (config.appearance_dim + self.METADATA_DIM)
        self.fuse = nn.Sequential(mlp(width, config.dimension, config.dimension),
                                  nn.LayerNorm(config.dimension))
        self.direction_head = mlp(config.dimension, config.dimension, 3)

    def forward(self, c):
        cfg = self.config
        sem = c["semantic"].float()
        b, v = sem.shape[:2]
        if v != cfg.max_views or sem.shape[2] != cfg.semantic_dim:
            raise ValueError("Pad view slots to max_views; wrong semantic channel count")
        vm = c["view_mask"].bool()
        if not vm.any(1).all():
            raise ValueError("No real camera view")
        scale = c["scene_scale_cm"].float()
        eye = c["eye_xyz_cm"].float()
        if not torch.isfinite(scale).all() or (scale <= 0).any() or not torch.isfinite(eye).all():
            raise ValueError("Invalid eye/scale")
        # Mask BEFORE sampling; padding may contain arbitrary values or NaNs.
        sem = torch.where(vm[..., None, None, None], sem, torch.zeros_like(sem))
        hp = sample(sem, c["head_uv"].float())
        hpv = c["head_point_valid"].bool() & vm[..., None] & c["head_valid"].bool()[..., None]
        if not torch.isfinite(hp[hpv]).all():
            raise ValueError("Nonfinite valid head appearance")
        hp = torch.where(hpv[..., None], hp, torch.zeros_like(hp))
        hv = hpv.any(-1)
        pooled = hp.sum(2) / hpv.sum(2).clamp_min(1)[..., None]
        app = self.appearance(pooled)
        app = torch.where(hv[..., None], app, torch.zeros_like(app))
        RT = c["RT"].float()
        centres = -torch.einsum("bvji,bvj->bvi", RT[..., :3], RT[..., 3])
        relcam = (centres - eye[:, None]) / scale[:, None, None]
        gv = c["gat_valid"].bool() & vm
        raw = torch.where(gv[..., None], c["gat_vector_world"].float(),
                          torch.zeros_like(c["gat_vector_world"]).float())
        boxvalid = c["head_valid"].bool() & vm
        bbox = torch.where(boxvalid[..., None], c["head_bbox_norm"].float(),
                           torch.zeros_like(c["head_bbox_norm"]).float())
        flags = torch.stack([hv, gv, vm], -1).float()
        meta = torch.cat([raw, relcam, RT[..., :3].reshape(b, v, 9), bbox, flags], -1)
        meta = torch.where(vm[..., None], meta, torch.zeros_like(meta))
        if not torch.isfinite(meta).all():
            raise ValueError("Nonfinite valid person metadata")
        h = self.fuse(torch.cat([app, meta], -1).flatten(1))
        direction = unit(self.direction_head(h))
        return h, direction

class InteractionBlock(nn.Module):
    def __init__(self, dimension, heads):
        super().__init__()
        self.attention = nn.MultiheadAttention(dimension, heads, dropout=0., batch_first=True)
        self.person_norm = nn.LayerNorm(dimension)
        self.ff = mlp(dimension, 2*dimension, dimension)
        self.ff_norm = nn.LayerNorm(dimension)
        self.gate = nn.Linear(2*dimension+7, dimension)
        self.delta = mlp(2*dimension+7, dimension, dimension)
        # A bounded, trainable residual amplitude starts at 0.1.
        self.update_logit = nn.Parameter(torch.tensor(-2.19722458))

    def forward(self, h, x, geometry, mask):
        delta, weights = self.attention(h[:, None], x, x, key_padding_mask=~mask,
                                        need_weights=True, average_attn_weights=True)
        h = self.person_norm(h + delta[:, 0])
        h = self.ff_norm(h + self.ff(h))
        context = torch.cat([x, h[:, None].expand_as(x), geometry], -1)
        delta = torch.sigmoid(self.gate(context)) * self.delta(context)
        x = x + torch.sigmoid(self.update_logit) * delta
        x = torch.where(mask[..., None], x, torch.zeros_like(x))
        return h, x, weights[:, 0]

class PersonCandidateModel(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.config = config or ModelConfig()
        cfg = self.config
        self.person = PersonEncoder(cfg)
        self.point_appearance = nn.Linear(cfg.semantic_dim, cfg.appearance_dim)
        # Per view: appearance + UV2 + camera observation3 + forward3
        # + projection/depth-known/appearance-allowed flags3.
        width = 7 + cfg.max_views * (cfg.appearance_dim+11)
        self.point_fuse = nn.Sequential(mlp(width, cfg.dimension, cfg.dimension),
                                        nn.LayerNorm(cfg.dimension))
        self.blocks = nn.ModuleList([InteractionBlock(cfg.dimension, cfg.heads)
                                      for _ in range(cfg.rounds)])
        self.refined_direction_head = mlp(cfg.dimension, cfg.dimension, 3)
        self.point_head = mlp(cfg.dimension, cfg.dimension, 1)

    def predict_initial(self, c):
        """Use BEFORE discrete candidate selection; never reads candidate coordinates."""
        return self.person(c)

    def freeze_initial(self):
        """After direction pretraining, freeze input encoder and seed final head from it."""
        self.refined_direction_head.load_state_dict(self.person.direction_head.state_dict())
        self.person.requires_grad_(False)
        for p in self.person.parameters():
            p.grad = None
        self.person.eval()

    def encode_candidates(self, c):
        cfg = self.config
        pts0 = c["query_xyz_cm"].float()
        mask = c["query_mask"].bool() & torch.isfinite(pts0).all(-1)
        eye = c["eye_xyz_cm"].float()
        scale = c["scene_scale_cm"].float()
        pts = torch.where(mask[..., None], pts0, eye[:, None])
        rel = (pts - eye[:, None]) / scale[:, None, None]
        radius = torch.linalg.vector_norm(rel, dim=-1)
        mask = mask & (radius > 1e-8)
        if not mask.any(1).all():
            raise ValueError("No finite, non-eye candidate; explicit abstention required")
        geom = torch.cat([rel, unit(rel), torch.log1p(radius)[..., None]], -1)
        geom = torch.where(mask[..., None], geom, torch.zeros_like(geom))
        vm = c["view_mask"].bool()
        # Padding geometry is not allowed to contaminate arithmetic.
        RT = torch.where(vm[..., None, None], c["RT"].float(), torch.zeros_like(c["RT"]).float())
        K = torch.where(vm[..., None, None], c["K"].float(), torch.zeros_like(c["K"]).float())
        hw = torch.where(vm[..., None], c["image_hw"].float(), torch.ones_like(c["image_hw"]).float())
        uv, z, projected = project(pts, K, RT, hw)
        projected = projected & vm[..., None] & mask[:, None]
        safe_uv = torch.nan_to_num(uv, nan=-2., posinf=2., neginf=-2.)
        depth = c["depth_cm"].float()
        valid_depth = c["depth_valid"].bool() & torch.isfinite(depth) & (depth > 0) & vm[..., None, None]
        clean_depth = torch.where(valid_depth, depth, torch.zeros_like(depth))
        # Nearest depth and validity must use the same raster pixel.
        surf = sample(clean_depth[:, :, None], safe_uv, "nearest").squeeze(-1)
        quality = sample(valid_depth.float()[:, :, None], safe_uv, "nearest").squeeze(-1) > .5
        known = projected & quality
        occluded = known & (z > surf + cfg.depth_margin_fraction*scale[:, None, None])
        unknown = projected & ~known
        appearance_mask = projected & ~occluded & (known | cfg.unknown_depth_appearance)
        sem = torch.where(vm[..., None, None, None], c["semantic"].float(),
                          torch.zeros_like(c["semantic"]).float())
        sampled = sample(sem, safe_uv)
        if not torch.isfinite(sampled[appearance_mask]).all():
            raise ValueError("Nonfinite visible appearance")
        sampled = torch.where(appearance_mask[..., None], sampled, torch.zeros_like(sampled))
        app = self.point_appearance(sampled)
        # Mask AFTER linear too: an invisible view must not leak its learned bias.
        app = torch.where(appearance_mask[..., None], app, torch.zeros_like(app))
        centres = -torch.einsum("bvji,bvj->bvi", RT[..., :3], RT[..., 3])
        obs = unit(pts[:, None] - centres[:, :, None])
        forward = RT[:, :, 2, :3][:, :, None].expand_as(obs)
        viewgeo = torch.cat([safe_uv, obs, forward], -1)
        viewgeo = torch.where(projected[..., None], viewgeo, torch.zeros_like(viewgeo))
        flags = torch.stack([projected, known, appearance_mask], -1).float()
        views = torch.cat([app, viewgeo, flags], -1).permute(0, 2, 1, 3).flatten(2)
        x = self.point_fuse(torch.cat([geom, views], -1))
        x = torch.where(mask[..., None], x, torch.zeros_like(x))
        diagnostics = dict(appearance_mask=appearance_mask, occluded=occluded,
                           depth_unknown=unknown, projected=projected, depth_known=known)
        return x, geom, mask, pts, diagnostics

    def forward(self, c):
        h, initial = self.predict_initial(c)
        # Mandatory for a production cache; smoke fixtures can omit this field.
        if "proposal_direction_world" in c:
            proposal = c["proposal_direction_world"].float()
            if not torch.isfinite(proposal).all() or not torch.allclose(
                    proposal, initial.detach(), atol=2e-5, rtol=2e-5):
                raise ValueError("Cached candidates were generated by a different initial direction")
        x, geom, mask, pts, diagnostics = self.encode_candidates(c)
        attentions = []
        for block in self.blocks:
            h, x, weights = block(h, x, geom, mask)
            attentions.append(weights)
        logits = self.point_head(x).squeeze(-1).masked_fill(~mask, -1e9)
        logp = F.log_softmax(logits, -1)
        p = torch.where(mask, logp.exp(), torch.zeros_like(logp))
        target = (p[..., None] * pts).sum(1)
        point_vector = target - c["eye_xyz_cm"].float()
        direction_valid = torch.linalg.vector_norm(point_vector, dim=-1) > 1e-6
        return dict(gaze_xyz_cm=target, probabilities=p, log_probabilities=logp,
                    initial_direction=initial, refined_direction=unit(self.refined_direction_head(h)),
                    point_direction=unit(point_vector), point_direction_valid=direction_valid,
                    candidate_mask=mask, interaction_attention=torch.stack(attentions, 1),
                    **diagnostics)
