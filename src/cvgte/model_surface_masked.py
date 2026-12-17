"""W5 padding adapter: original parameters, depth weighting, loss and heads."""
import torch
from torch.nn import functional as F
from .model import RayMarchingDecoder,camera_project,sample_maps

class SurfaceDecoder(RayMarchingDecoder):
    def forward(self,cache,use_depth=True):
        if "query_mask" not in cache:
            return super().forward(cache,use_depth)
        points=cache["query_xyz_m"].float()
        mask=cache["query_mask"].bool()
        if mask.shape!=points.shape[:2] or not mask.any(-1).all():
            raise ValueError("Empty surface pool must be recorded as abstention before decoder")
        uv,z,valid=camera_project(points,cache["K"],cache["RT"],cache["image_hw"])
        uv=torch.nan_to_num(uv,nan=-10.,posinf=10.,neginf=-10.)
        sem=sample_maps(cache["semantic"].float(),uv)
        surface=sample_maps(cache["depth_m"].unsqueeze(2),uv).squeeze(-1)
        valid &= torch.isfinite(surface)&(surface>0)&torch.isfinite(sem).all(-1)
        if "depth_valid" in cache:
            b,c,h,w=cache["depth_valid"].shape
            quality=F.grid_sample(cache["depth_valid"].float().reshape(b*c,1,h,w),
                (2*uv-1).reshape(b*c,1,-1,2),mode="nearest",align_corners=False).reshape(b,c,-1)
            valid &= quality>.5
        valid &= mask[:,None,:]
        delta=(surface-z)/cache["scene_scale_m"][:,None,None]
        delta=torch.where(valid,delta,torch.zeros_like(delta))
        adapted=dict(cache,sampled_semantic=sem,uv=uv,delta=delta,valid=valid)
        return super().forward(adapted,use_depth)
