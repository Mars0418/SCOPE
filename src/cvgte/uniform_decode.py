"""GT-only supervision and three decoders; no surface target, ROI or GT sampling."""
import torch
from torch.nn import functional as F
from .model import camera_project

DECODE_METHODS = ("global_mean", "argmax", "local_mean")

def gt2d_distribution(prediction, labels, temperature=.01):
    uv = prediction["uv"]
    camera_valid = prediction.get("projection_valid", prediction["valid"])
    supported = prediction["valid"].any(1)
    mask = camera_valid & labels["location_valid"].unsqueeze(-1) & supported.unsqueeze(1)
    distance = (uv-labels["uv"].unsqueeze(-2)).square().sum(-1)
    score = (-distance/temperature).masked_fill(~mask, -1e8)
    per_view = torch.softmax(score, -1)*mask
    per_view = per_view/per_view.sum(-1, keepdim=True).clamp_min(1e-12)
    usable = mask.any(-1)
    target = per_view.sum(1)/usable.sum(1, keepdim=True).clamp_min(1)
    return target, usable.any(1)

def gt2d_loss(prediction, labels, kl_weight=10., semantic_temperature=.01):
    target, usable = gt2d_distribution(prediction, labels, semantic_temperature)
    each = (target*(target.clamp_min(1e-12).log()-prediction["log_probabilities"])).sum(-1)
    kl = each[usable].mean() if usable.any() else prediction["log_probabilities"].sum()*0.
    mask = labels["inout_valid"].bool()
    bce = F.binary_cross_entropy(
        prediction["inout_probability"][mask].clamp(1e-6,1-1e-6),
        labels["inout"][mask].float()) if mask.any() else kl*0.
    return kl_weight*kl+bce, {"kl":kl.detach(), "inout_bce":bce.detach(),
        "spatial_samples":usable.sum().detach(), "inout_views":mask.sum().detach()}

def select_xyz(points, probabilities, scale, method, radius_fraction=.02):
    if method not in DECODE_METHODS:
        raise ValueError("unknown decoding method")
    peak = probabilities.argmax(-1)
    peak_xyz = points.gather(1,peak[:,None,None].expand(-1,1,3)).squeeze(1)
    if method == "global_mean":
        local = torch.ones_like(probabilities,dtype=torch.bool)
        result = (probabilities[...,None]*points).sum(1)
    elif method == "argmax":
        local = torch.zeros_like(probabilities,dtype=torch.bool)
        local.scatter_(1,peak[:,None],True)
        result = peak_xyz
    else:
        if radius_fraction<=0: raise ValueError("local radius must be positive")
        distances = torch.linalg.vector_norm(points-peak_xyz[:,None],dim=-1)
        local = distances<=radius_fraction*scale[:,None]
        # Always includes its own peak; identical points remain valid.
        weight = probabilities*local
        weight = weight/weight.sum(-1,keepdim=True).clamp_min(1e-12)
        result = (weight[...,None]*points).sum(1)
    return result, {"peak_index":peak, "local_count":local.sum(-1),
        "local_mass":(probabilities*local).sum(-1)}

def decode_prediction(prediction, inputs, method, radius_fraction=.02, gamma=10.):
    xyz,diagnostic = select_xyz(inputs["query_xyz_m"],prediction["probabilities"],
        inputs["scene_scale_m"],method,radius_fraction)
    uv,z,_ = camera_project(xyz[:,None],inputs["K"],inputs["RT"],inputs["image_hw"])
    uv,z = uv.squeeze(2),z.squeeze(2)
    gate = (torch.sigmoid(gamma*uv)*torch.sigmoid(gamma*(1-uv))).prod(-1)
    gate *= torch.sigmoid(gamma*z/inputs["scene_scale_m"][:,None].clamp_min(1e-8))
    learned = prediction["learned_inout_probability"]
    return {"gaze_xyz_m":xyz, "reprojected_uv":uv, "inout_probability":learned*gate,
        "camera_z":z, **diagnostic}

def projected_heatmap(points, probabilities, K, RT, size=448, sigma_pixels=4.):
    """Rasterized display only; returns unconditional in-frame probability mass."""
    import numpy as np
    import cv2
    points,probabilities=np.asarray(points,float),np.asarray(probabilities,float)
    cam=points@np.asarray(RT)[:,:3].T+np.asarray(RT)[:,3]
    pixel=cam@np.asarray(K).T
    with np.errstate(divide="ignore",invalid="ignore"):
        uv=pixel[:,:2]/pixel[:,2:]
    valid=(cam[:,2]>0)&np.isfinite(uv).all(1)&(uv>=0).all(1)&(uv<size).all(1)
    mass=float(probabilities[valid].sum())
    image=np.zeros((size,size),np.float64)
    if not valid.any():return image,{"in_frame_mass":0.,"out_of_frame_mass":float(probabilities.sum())}
    # Bilinear point splats, followed by a fixed Gaussian blur.
    q=uv[valid];p=probabilities[valid]
    lo=np.floor(q).astype(int);frac=q-lo
    for dx,dy in [(0,0),(1,0),(0,1),(1,1)]:
        x=np.clip(lo[:,0]+dx,0,size-1);y=np.clip(lo[:,1]+dy,0,size-1)
        weight=p*(frac[:,0] if dx else 1-frac[:,0])*(frac[:,1] if dy else 1-frac[:,1])
        np.add.at(image,(y,x),weight)
    image=cv2.GaussianBlur(image,(0,0),sigma_pixels,borderType=cv2.BORDER_CONSTANT)
    if image.sum()>0:image*=mass/image.sum()
    return image,{"in_frame_mass":mass,"out_of_frame_mass":float(probabilities.sum()-mass)}
