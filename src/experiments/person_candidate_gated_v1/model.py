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

def source_uv(uv, K, hw, distortion):
    """Undistorted normalized UV -> original RGB UV (OpenCV rational 8 coefficients).
    Camera K and hw are expressed at the same resolution. Used for RGB support,
    never target labels. Padded cameras are sanitized by the caller.
    """
    pix = uv * hw.flip(-1).unsqueeze(2)
    x = (pix[..., 0]-K[..., 0, 2, None])/K[..., 0, 0, None].clamp_min(1e-8)
    y = (pix[..., 1]-K[..., 1, 2, None])/K[..., 1, 1, None].clamp_min(1e-8)
    x, y = x.clamp(-100, 100), y.clamp(-100, 100)
    k1,k2,p1,p2,k3,k4,k5,k6 = distortion.unbind(-1)
    k1,k2,p1,p2,k3,k4,k5,k6 = [a[...,None] for a in (k1,k2,p1,p2,k3,k4,k5,k6)]
    r2=x*x+y*y
    den=1+k4*r2+k5*r2*r2+k6*r2*r2*r2
    den=torch.where(den.abs()<1e-8, torch.full_like(den,1e-8), den)
    radial=(1+k1*r2+k2*r2*r2+k3*r2*r2*r2)/den
    xd=x*radial+2*p1*x*y+p2*(r2+2*x*x)
    yd=y*radial+p1*(r2+2*y*y)+2*p2*x*y
    return torch.stack([(xd*K[...,0,0,None]+K[...,0,2,None])/hw[...,1,None],
                        (yd*K[...,1,1,None]+K[...,1,2,None])/hw[...,0,None]],-1)

def valid_rgb(c, uv, projected):
    if "rgb_distortion" in c:
        vm=c["view_mask"].bool()
        k=torch.where(vm[...,None,None],c["K"].float(),torch.eye(3,device=uv.device))
        hw=torch.where(vm[...,None],c["image_hw"].float(),torch.ones_like(c["image_hw"]))
        dist=torch.where(vm[...,None],c["rgb_distortion"].float(),torch.zeros_like(c["rgb_distortion"]))
        src=source_uv(uv,k,hw,dist)
        projected=projected & torch.isfinite(src).all(-1) & (src>=0).all(-1) & (src<1).all(-1)
    if "rgb_support" in c:
        projected=projected & (sample(c["rgb_support"].float()[:,:,None],uv,"nearest").squeeze(-1)>.5)
    return projected

def correct_gat_vectors(raw, crop_to_camera, RT):
    """Pure rotations, retaining the raw magnitude; no W1 or gaze-local frame."""
    camera = torch.einsum("bvij,bvj->bvi", crop_to_camera, raw)
    return torch.einsum("bvji,bvj->bvi", RT[..., :3], camera)

def pool_heads(c):
    """Frozen, deterministic head pooling; optional float32 cache is exact input reuse."""
    vm=c["view_mask"].bool()
    if "head_pooled" in c:
        pooled=c["head_pooled"].float()
        hv=c["head_pooled_valid"].bool() & vm
        if not torch.isfinite(pooled[hv]).all():raise ValueError("Invalid cached head features")
        return torch.where(hv[...,None],pooled,torch.zeros_like(pooled)),hv
    sem=torch.where(vm[...,None,None,None],c["semantic"].float(),torch.zeros_like(c["semantic"]).float())
    hp=sample(sem,c["head_uv"].float())
    hpv=c["head_point_valid"].bool() & vm[...,None] & c["head_valid"].bool()[...,None]
    hpv=valid_rgb(c,c["head_uv"].float(),hpv)
    if not torch.isfinite(hp[hpv]).all():raise ValueError("Nonfinite valid head appearance")
    hp=torch.where(hpv[...,None],hp,torch.zeros_like(hp))
    return hp.sum(2)/hpv.sum(2).clamp_min(1)[...,None],hpv.any(-1)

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
        vm = c["view_mask"].bool()
        b, v = vm.shape
        if v != cfg.max_views:
            raise ValueError("Pad view slots to max_views")
        if not vm.any(1).all():
            raise ValueError("No real camera view")
        scale = c["scene_scale_cm"].float()
        eye = c["eye_xyz_cm"].float()
        if not torch.isfinite(scale).all() or (scale <= 0).any() or not torch.isfinite(eye).all():
            raise ValueError("Invalid eye/scale")
        pooled, hv = pool_heads(c)
        if pooled.shape != (b,v,cfg.semantic_dim):
            raise ValueError("Wrong pooled semantic dimensions")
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
        # Candidate stream has the same residual/LN/FFN stages as a Transformer block.
        self.candidate_norm = nn.LayerNorm(dimension)
        self.candidate_ff = mlp(dimension, 2*dimension, dimension)
        self.candidate_ff_norm = nn.LayerNorm(dimension)
        # A bounded, trainable residual amplitude starts at 0.1.
        self.update_logit = nn.Parameter(torch.tensor(-2.19722458))

    def forward(self, h, x, geometry, mask):
        delta, weights = self.attention(h[:, None], x, x, key_padding_mask=~mask,
                                        need_weights=True, average_attn_weights=True)
        h = self.person_norm(h + delta[:, 0])
        h = self.ff_norm(h + self.ff(h))
        context = torch.cat([x, h[:, None].expand_as(x), geometry], -1)
        delta = torch.sigmoid(self.gate(context)) * self.delta(context)
        x = self.candidate_norm(x + torch.sigmoid(self.update_logit) * delta)
        x = self.candidate_ff_norm(x + self.candidate_ff(x))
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
        self.global_appearance = nn.Linear(cfg.semantic_dim, cfg.appearance_dim)
        # [h^L, s_bar_v, g_v, c_v (centre3+rotation9), frame mass, visible mass].
        self.inout_head = mlp(cfg.dimension+2*cfg.appearance_dim+12+2, cfg.dimension, 1)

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
        projected = valid_rgb(c, uv, projected & vm[..., None] & mask[:, None])
        safe_uv = torch.nan_to_num(uv, nan=-2., posinf=2., neginf=-2.)
        if "cached_depth_known" in c:
            known=projected & c["cached_depth_known"].bool()
            occluded=known & c["cached_occluded"].bool()
            unknown=projected & ~known
        else:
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
                           depth_unknown=unknown, projected=projected, depth_known=known,
                           candidate_appearance=app, candidate_geometry=geom,
                           m_frame=projected, m_vis=appearance_mask)
        return x, geom, mask, pts, diagnostics

    def predict_inout(self, c, h, p, target, diagnostics):
        """Shared per-view head; no annotation or measured target enters this branch."""
        vm=c["view_mask"].bool();b,v=vm.shape;cfg=self.config
        sem=torch.where(vm[...,None,None,None],c["semantic"].float(),torch.zeros_like(c["semantic"]).float())
        if "rgb_support" in c:
            support=F.adaptive_avg_pool2d(c["rgb_support"].float().reshape(b*v,1,*c["rgb_support"].shape[-2:]),sem.shape[-2:]).reshape(b,v,1,*sem.shape[-2:])
        else:
            support=torch.ones_like(sem[:,:,:1])
        support=support*vm[...,None,None,None]
        pooled=(sem*support).sum((-2,-1))/support.sum((-2,-1)).clamp_min(1e-8)
        g=self.global_appearance(pooled)
        g=torch.where(vm[...,None],g,torch.zeros_like(g))
        frame_mass=(p[:,None]*diagnostics["m_frame"]).sum(-1)
        weights=p[:,None]*diagnostics["m_vis"]
        vis_mass=weights.sum(-1)
        sv=(weights[...,None]*diagnostics["candidate_appearance"]).sum(2)/vis_mass.clamp_min(1e-8)[...,None]
        rt=torch.where(vm[...,None,None],c["RT"].float(),torch.zeros_like(c["RT"]).float())
        k=torch.where(vm[...,None,None],c["K"].float(),torch.eye(3,device=h.device))
        hw=torch.where(vm[...,None],c["image_hw"].float(),torch.ones_like(c["image_hw"]))
        centres=-torch.einsum("bvji,bvj->bvi",rt[...,:3],rt[...,3])
        rel=(centres-c["eye_xyz_cm"][:,None])/c["scene_scale_cm"][:,None,None]
        camera=torch.cat([rel,rt[...,:3].reshape(b,v,9)],-1)
        camera=torch.where(vm[...,None],camera,torch.zeros_like(camera))
        features=torch.cat([h[:,None].expand(-1,v,-1),sv,g,camera,frame_mass[...,None],vis_mass[...,None]],-1)
        logits=self.inout_head(features).squeeze(-1)
        uv,z,_=project(target[:,None],k,rt,hw)
        edges=[uv,1-uv]
        if "rgb_distortion" in c:
            dist=torch.where(vm[...,None],c["rgb_distortion"].float(),torch.zeros_like(c["rgb_distortion"]))
            src=source_uv(uv,k,hw,dist)
            edges.extend([src,1-src])
        edges.append((z/c["scene_scale_cm"][:,None,None])[...,None])
        gate_log=F.logsigmoid(cfg.inout_gate_sharpness*torch.cat(edges,-1)).sum(-1).squeeze(-1)
        logprob=F.logsigmoid(logits)+gate_log
        # Padded views are explicit invalid predictions and excluded by the loss mask.
        prob=torch.where(vm,logprob.exp(),torch.zeros_like(logprob))
        return dict(inout_probability=prob,inout_log_probability=logprob,inout_logits=logits,
                    inout_geometric_gate=torch.where(vm,gate_log.exp(),torch.zeros_like(gate_log)),
                    global_appearance=g,view_appearance=sv,camera_geometry=camera,
                    frame_probability_mass=frame_mass,visible_probability_mass=vis_mass)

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
        io=self.predict_inout(c,h,p,target,diagnostics)
        return dict(gaze_xyz_cm=target,person_token=h, probabilities=p, log_probabilities=logp,
                    initial_direction=initial, refined_direction=unit(self.refined_direction_head(h)),
                    point_direction=unit(point_vector), point_direction_valid=direction_valid,
                    candidate_mask=mask, interaction_attention=torch.stack(attentions, 1),
                    **diagnostics, **io)
