"""Direct multiview XYZ decoder. No eye, gaze prior, ray sampling or depth inputs."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import roi_align

INPUT_KEYS = ('semantic', 'head_bbox', 'head_valid', 'view_valid', 'K', 'RT',
              'image_hw', 'world_origin', 'world_scale')


def normalized_projection(xyz, inputs, epsilon=.001, positive_only=True):
    """Stable training projection; validity is never used to discard supervision."""
    origin, scale = inputs['world_origin'].float(), inputs['world_scale'].float()
    point = (xyz.float() - origin) / scale[:, None]
    RT = inputs['RT'].float()
    translation = (torch.einsum('bvij,bj->bvi', RT[..., :3], origin) + RT[..., 3]) / scale[:, None, None]
    camera = torch.einsum('bvij,bj->bvi', RT[..., :3], point) + translation
    z = camera[..., 2]
    homogeneous = torch.einsum('bvij,bvj->bvi', inputs['K'].float(), camera)
    denominator = z.clamp_min(epsilon) if positive_only else torch.where(z < 0, -z.abs().clamp_min(epsilon), z.abs().clamp_min(epsilon))
    uv = homogeneous[..., :2] / denominator[..., None]
    hw = inputs['image_hw'].float()
    uv = uv / torch.stack((hw[..., 1], hw[..., 0]), -1)
    return uv, z


def geometry_tokens(inputs, height, width):
    """World-space camera centers and pixel viewing directions, not gaze rays."""
    K, RT = inputs['K'].float(), inputs['RT'].float()
    rotation = RT[..., :3]
    centers = -torch.einsum('bvji,bvj->bvi', rotation, RT[..., 3])
    centers = (centers - inputs['world_origin'][:, None]) / inputs['world_scale'][:, None, None]
    y, x = torch.meshgrid((torch.arange(height, device=K.device) + .5) / height,
                          (torch.arange(width, device=K.device) + .5) / width, indexing='ij')
    xy = torch.stack((x.flatten(), y.flatten()), -1)
    b, v = K.shape[:2]
    def directions(coords):
        hw = inputs['image_hw'].float()
        wh = torch.stack((hw[..., 1], hw[..., 0]), -1)
        pixels = coords * wh[..., None, :]
        homogeneous = torch.cat((pixels, torch.ones_like(pixels[..., :1])), -1)
        camera = torch.einsum('bvij,bvqj->bvqi', torch.linalg.inv(K), homogeneous)
        return F.normalize(torch.einsum('bvji,bvqj->bvqi', rotation, camera), dim=-1)
    patch_xy = xy[None, None].expand(b, v, -1, -1)
    patch_direction = directions(patch_xy)
    boxes = inputs['head_bbox'].float()
    head_xy = (boxes[..., :2] + boxes[..., 2:]) / 2
    head_direction = directions(head_xy[..., None, :]).squeeze(-2)
    patch_geometry = torch.cat((centers[..., None, :].expand_as(patch_direction), patch_direction), -1)
    head_geometry = torch.cat((centers, head_direction), -1)
    return patch_geometry, head_geometry, patch_xy, head_xy


def position_encoding(xy, dimension):
    frequency = torch.arange(dimension // 4, device=xy.device, dtype=torch.float32)
    frequency = 10000 ** (-frequency / max(dimension // 4 - 1, 1))
    phases = xy.float()[..., None] * (2 * math.pi) * frequency
    return torch.cat((phases[..., 0, :].sin(), phases[..., 0, :].cos(),
                      phases[..., 1, :].sin(), phases[..., 1, :].cos()), -1)


class MultiViewXYZDecoder(nn.Module):
    def __init__(self, semantic_dim=1024, dimension=256, heads=8,
                 local_layers=2, decoder_layers=3, dropout=.1):
        super().__init__()
        if dimension % 4 or dimension % heads:
            raise ValueError('Dimension must be divisible by four and attention heads')
        self.arguments = dict(semantic_dim=semantic_dim, dimension=dimension, heads=heads,
                              local_layers=local_layers, decoder_layers=decoder_layers, dropout=dropout)
        self.feature_projection = nn.Linear(semantic_dim, dimension)
        self.geometry_encoder = nn.Sequential(nn.Linear(6, dimension), nn.GELU(), nn.Linear(dimension, dimension))
        self.box_encoder = nn.Sequential(nn.Linear(5, dimension), nn.GELU(), nn.Linear(dimension, dimension))
        self.missing_head = nn.Parameter(torch.zeros(1, 1, dimension))
        encoder = nn.TransformerEncoderLayer(dimension, heads, dimension * 4, dropout,
                                             activation='gelu', batch_first=True, norm_first=True)
        self.local = nn.TransformerEncoder(encoder, local_layers, nn.LayerNorm(dimension), enable_nested_tensor=False)
        decoder = nn.TransformerDecoderLayer(dimension, heads, dimension * 4, dropout,
                                             activation='gelu', batch_first=True, norm_first=True)
        self.cross_view = nn.TransformerDecoder(decoder, decoder_layers, nn.LayerNorm(dimension))
        self.gaze_query = nn.Parameter(torch.randn(1, 1, dimension) * .02)
        self.xyz_head = nn.Sequential(nn.Linear(dimension, 128), nn.GELU(), nn.Linear(128, 3))
        self.inout_head = nn.Sequential(nn.Linear(2 * dimension, 128), nn.GELU(), nn.Linear(128, 1))
        nn.init.normal_(self.xyz_head[-1].weight, std=.001)
        nn.init.zeros_(self.xyz_head[-1].bias)

    def forward(self, inputs):
        missing = set(INPUT_KEYS) - set(inputs)
        if missing:
            raise ValueError('Missing direct-XYZ inputs: ' + str(sorted(missing)))
        semantic = inputs['semantic'].detach().float()
        b, v, f, h, w = semantic.shape
        valid = inputs['view_valid'].bool()
        if not valid.any(-1).all():
            raise ValueError('Each sample needs at least one valid view')
        boxes = inputs['head_bbox'].float()
        head_valid = inputs['head_valid'].bool() & valid
        # ROI precedes trainable projection: no backward through frozen feature maps.
        indices = torch.arange(b * v, device=semantic.device, dtype=torch.float32)[:, None]
        scaled_boxes = boxes.reshape(-1, 4) * boxes.new_tensor([w, h, w, h])
        roi = roi_align(semantic.reshape(b * v, f, h, w),
                        torch.cat((indices, scaled_boxes), -1), (3, 3),
                        spatial_scale=1., sampling_ratio=2, aligned=True).mean((-1, -2))
        roi = roi.reshape(b, v, f) * head_valid[..., None]
        patch_geo, head_geo, patch_xy, head_xy = geometry_tokens(inputs, h, w)
        box_xywh = torch.cat(((boxes[..., :2] + boxes[..., 2:]) / 2,
                              boxes[..., 2:] - boxes[..., :2], head_valid[..., None].float()), -1)
        box_hint = self.box_encoder(box_xywh)
        patches = self.feature_projection(semantic.flatten(-2).transpose(-1, -2))
        patches = patches + self.geometry_encoder(patch_geo) + position_encoding(patch_xy, patches.shape[-1]) + box_hint[..., None, :]
        head = self.feature_projection(roi) + self.geometry_encoder(head_geo) + box_hint
        head = head + position_encoding(head_xy, head.shape[-1]) + (~head_valid)[..., None] * self.missing_head
        tokens = torch.cat((patches, head[..., None, :]), -2)
        local = self.local(tokens.reshape(b * v, h * w + 1, -1)).reshape(b, v, h * w + 1, -1)
        memory = local.reshape(b, v * (h * w + 1), -1)
        padding = (~valid)[..., None].expand(b, v, h * w + 1).reshape(b, -1)
        query = self.cross_view(self.gaze_query.expand(b, -1, -1), memory,
                                memory_key_padding_mask=padding).squeeze(1)
        xyz_normalized = self.xyz_head(query)
        xyz = inputs['world_origin'].float() + inputs['world_scale'][:, None].float() * xyz_normalized.float()
        inout = self.inout_head(torch.cat((query[:, None].expand(-1, v, -1), local[:, :, -1]), -1)).squeeze(-1)
        uv, z = normalized_projection(xyz, inputs)
        return {'gaze_xyz': xyz, 'gaze_xyz_m': xyz, 'xyz_normalized': xyz_normalized,
                'inout_logits': inout, 'inout_probability': torch.sigmoid(inout),
                'reprojected_uv': uv, 'normalized_camera_z': z,
                'coordinate_unit': 'raw_calibration_unit'}


def direct_xyz_loss(prediction, labels, beta=.01, front_weight=.1):
    mask = labels['location_valid'].bool()
    error = F.smooth_l1_loss(prediction['reprojected_uv'].float(), labels['uv'].float(),
                            reduction='none', beta=beta).mean(-1)
    count = mask.sum(-1)
    usable = count > 0
    zero = prediction['gaze_xyz'].sum() * 0.
    localization = ((error * mask).sum(-1) / count.clamp_min(1))[usable].mean() if usable.any() else zero
    front_error = F.relu(.01 - prediction['normalized_camera_z'].float()).square()
    front = ((front_error * mask).sum(-1) / count.clamp_min(1))[usable].mean() if usable.any() else zero
    imask = labels['inout_valid'].bool()
    bce = F.binary_cross_entropy_with_logits(prediction['inout_logits'][imask].float(),
                                             labels['inout'][imask].float()) if imask.any() else zero
    return localization + bce + front_weight * front, {
        'localization': localization.detach(), 'inout_bce': bce.detach(), 'front': front.detach(),
        'spatial_samples': usable.sum().detach(), 'inout_views': imask.sum().detach(),
        'supervised_samples': (usable | imask.any(-1)).sum().detach()}
