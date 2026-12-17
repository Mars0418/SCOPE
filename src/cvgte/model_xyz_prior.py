"""Frozen GazeLLE image prior, added to the otherwise unchanged XYZ decoder."""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import roi_align
from .model_xyz import MultiViewXYZDecoder, INPUT_KEYS, geometry_tokens, position_encoding, normalized_projection

PRIOR_INPUT_KEYS = INPUT_KEYS + ('prior_heatmap', 'prior_inout_probability', 'prior_valid')


class MultiViewXYZPriorDecoder(MultiViewXYZDecoder):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        dimension = self.arguments['dimension']
        self.prior_encoder = nn.Sequential(nn.Linear(3, 64), nn.GELU(), nn.Linear(64, dimension))
        nn.init.zeros_(self.prior_encoder[-1].weight)
        nn.init.zeros_(self.prior_encoder[-1].bias)

    def prior_features(self, inputs, h, w):
        valid = (inputs['prior_valid'].bool() & inputs['head_valid'].bool() & inputs['view_valid'].bool()).detach()
        heat = inputs['prior_heatmap'].detach().float()
        b, v = heat.shape[:2]
        heat = F.interpolate(heat.reshape(b*v, 1, *heat.shape[-2:]), size=(h,w), mode='area').reshape(b,v,h*w,1)
        confidence = inputs['prior_inout_probability'].detach().float()
        values = torch.cat((heat * valid[...,None,None],
            (confidence * valid)[...,None,None].expand(b,v,h*w,1),
            valid.float()[...,None,None].expand(b,v,h*w,1)), -1)
        return self.prior_encoder(values)

    def forward(self, inputs):
        missing = set(PRIOR_INPUT_KEYS) - set(inputs)
        if missing:
            raise ValueError('Missing XYZ-prior inputs: ' + str(sorted(missing)))
        semantic = inputs['semantic'].detach().float()
        b,v,f,h,w = semantic.shape
        valid = inputs['view_valid'].bool()
        if not valid.any(-1).all():
            raise ValueError('Each sample needs at least one valid view')
        boxes = inputs['head_bbox'].float()
        head_valid = inputs['head_valid'].bool() & valid
        indices = torch.arange(b*v, device=semantic.device, dtype=torch.float32)[:,None]
        scaled_boxes = boxes.reshape(-1,4) * boxes.new_tensor([w,h,w,h])
        roi = roi_align(semantic.reshape(b*v,f,h,w), torch.cat((indices,scaled_boxes),-1),
                        (3,3), spatial_scale=1., sampling_ratio=2, aligned=True).mean((-1,-2))
        roi = roi.reshape(b,v,f) * head_valid[...,None]
        patch_geo, head_geo, patch_xy, head_xy = geometry_tokens(inputs,h,w)
        box_xywh = torch.cat(((boxes[...,:2]+boxes[...,2:])/2,
                              boxes[...,2:]-boxes[...,:2],head_valid[...,None].float()),-1)
        box_hint = self.box_encoder(box_xywh)
        patches = self.feature_projection(semantic.flatten(-2).transpose(-1,-2))
        patches = patches + self.geometry_encoder(patch_geo) + position_encoding(patch_xy,patches.shape[-1]) + box_hint[...,None,:]
        patches = patches + self.prior_features(inputs,h,w)
        head = self.feature_projection(roi) + self.geometry_encoder(head_geo) + box_hint
        head = head + position_encoding(head_xy,head.shape[-1]) + (~head_valid)[...,None] * self.missing_head
        tokens = torch.cat((patches,head[...,None,:]),-2)
        local = self.local(tokens.reshape(b*v,h*w+1,-1)).reshape(b,v,h*w+1,-1)
        memory = local.reshape(b,v*(h*w+1),-1)
        padding = (~valid)[...,None].expand(b,v,h*w+1).reshape(b,-1)
        query = self.cross_view(self.gaze_query.expand(b,-1,-1),memory,memory_key_padding_mask=padding).squeeze(1)
        xyz_normalized = self.xyz_head(query)
        xyz = inputs['world_origin'].float() + inputs['world_scale'][:,None].float()*xyz_normalized.float()
        inout = self.inout_head(torch.cat((query[:,None].expand(-1,v,-1),local[:,:,-1]),-1)).squeeze(-1)
        uv,z = normalized_projection(xyz,inputs)
        return dict(gaze_xyz=xyz,gaze_xyz_m=xyz,xyz_normalized=xyz_normalized,inout_logits=inout,
                    inout_probability=torch.sigmoid(inout),reprojected_uv=uv,normalized_camera_z=z,
                    coordinate_unit='raw_calibration_unit')
