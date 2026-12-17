"""GT3D KL + radian angular errors + masked in/out BCE; no depth target."""
import torch
from torch.nn import functional as F
from .config import LossConfig

def angular_radians(pred, gt):
    """Exact geodesic angle via atan2, avoiding acos endpoint gradients.
    A zero prediction is penalized by pi/2, never incorrectly rewarded with zero.
    Valid exact parallel/antiparallel endpoints use PyTorch's finite zero subgradient.
    """
    pn=torch.linalg.vector_norm(pred,dim=-1);gn=torch.linalg.vector_norm(gt,dim=-1)
    valid=(pn>1e-8)&(gn>1e-8)
    fallback=torch.zeros_like(pred);fallback[...,0]=1
    a=F.normalize(torch.where(valid[...,None],pred,fallback),dim=-1,eps=1e-8)
    b=F.normalize(torch.where(valid[...,None],gt,fallback),dim=-1,eps=1e-8)
    theta=torch.atan2(torch.linalg.vector_norm(torch.cross(a,b,dim=-1),dim=-1),(a*b).sum(-1))
    return torch.where(valid,theta,torch.full_like(theta,torch.pi/2))

def angular_degrees(pred, gt):
    valid=(torch.linalg.vector_norm(pred,dim=-1)>1e-8)&(torch.linalg.vector_norm(gt,dim=-1)>1e-8)
    value=torch.rad2deg(angular_radians(pred,gt))
    return torch.where(valid,value,torch.full_like(value,float("nan")))

def direction_pretrain_loss(initial, labels, eye):
    target = labels["target_xyz_cm"].float()
    good = labels["target_valid"].bool() & torch.isfinite(target).all(-1)
    delta = torch.where(good[:, None], target-eye, torch.ones_like(target))
    good = good & (torch.linalg.vector_norm(delta, dim=-1) > 1e-6)
    each = angular_radians(initial, F.normalize(delta, dim=-1))
    loss = each[good].mean() if good.any() else initial.sum()*0.
    return loss, int(good.sum())

def joint_loss(out, labels, c, config=None):
    cfg = config or LossConfig()
    pts = c["query_xyz_cm"].float()
    mask = out["candidate_mask"]
    target = labels["target_xyz_cm"].float()
    eye = c["eye_xyz_cm"].float()
    good = labels["target_valid"].bool() & torch.isfinite(target).all(-1)
    target = torch.where(good[:, None], target, eye+1)
    delta = target-eye
    good = good & (torch.linalg.vector_norm(delta, dim=-1) > 1e-6) & mask.any(-1)
    # No implicit 2D in-frame gate. Explicit target_valid controls 3D supervision.
    safe_pts = torch.where(mask[..., None], pts, torch.zeros_like(pts))
    sigma = cfg.target_sigma_fraction * c["scene_scale_cm"].float()
    with torch.no_grad():
        energy = ((safe_pts.double()-target[:, None].double())**2).sum(-1) / (2*sigma[:, None].double()**2)
        energy = energy.masked_fill(~mask, torch.inf)
        energy = energy-energy.amin(-1, keepdim=True)
        q = torch.softmax((-energy).masked_fill(~mask, -1e30), -1).float()
        q = torch.where(mask & good[:, None], q, torch.zeros_like(q))
    kl_each = (q*(q.clamp_min(1e-30).log()-out["log_probabilities"])).sum(-1)
    gt = F.normalize(delta, dim=-1, eps=1e-8)
    zero = out["log_probabilities"].sum()*0.
    terms = {"kl": kl_each, "refined_direction": angular_radians(out["refined_direction"], gt),
             "final_point_angle": angular_radians(out["point_direction"], gt),
             "initial_direction": angular_radians(out["initial_direction"], gt)}
    # Zero-length prediction: pi/2 penalty; angle metric remains undefined.
    means = {k: v[good].mean() if good.any() else zero for k, v in terms.items()}
    weights = dict(kl=cfg.kl_weight, refined_direction=cfg.refined_direction_weight,
                   final_point_angle=cfg.final_point_angle_weight,
                   initial_direction=cfg.initial_direction_weight, inout=cfg.inout_weight)
    io_good=torch.zeros_like(c["view_mask"],dtype=torch.bool)
    io_loss=zero
    if "inout" in labels or "inout_valid" in labels:
        if not {"inout","inout_valid"} <= labels.keys():
            raise ValueError("inout requires its explicit validity mask")
        io_target=labels["inout"].float()
        io_good=labels["inout_valid"].bool() & c["view_mask"].bool()
        if io_target.shape != io_good.shape or io_good.shape != out["inout_probability"].shape:
            raise ValueError("in/out label shape mismatch")
        if not torch.isfinite(io_target[io_good]).all() or ((io_target[io_good]<0)|(io_target[io_good]>1)).any():
            raise ValueError("Invalid in/out label")
        if io_good.any():
            lp=out["inout_log_probability"][io_good].clamp_max(-1e-7)
            y=io_target[io_good]
            # Stable BCE of sigmoid(logit) * geometric gate, in log space.
            io_loss=(-(y*lp+(1-y)*torch.log(-torch.expm1(lp)))).mean()
    means["inout"]=io_loss
    total = sum(weights[k]*means[k] for k in means)
    detail = {k: float(v.detach()) for k, v in means.items()}
    detail.update(total=float(total.detach()), supervised_samples=int((good|io_good.any(-1)).sum()),
                  supervised_3d_samples=int(good.sum()),inout_views=int(io_good.sum()),angle_unit="radian",
                  weights=weights, target_distribution=q)
    return total, detail

def decode(out, c, method="global_mean", local_radius_fraction=.02):
    pts = c["query_xyz_cm"].float()
    mask = out["candidate_mask"]
    pts = torch.where(mask[..., None], pts, torch.zeros_like(pts))
    p = out["probabilities"]
    if method == "global_mean":
        return (pts*p[..., None]).sum(1)
    peak = pts[torch.arange(len(pts), device=pts.device), p.argmax(-1)]
    if method == "argmax":
        return peak
    if method != "local_mean":
        raise ValueError(method)
    near = torch.linalg.vector_norm(pts-peak[:, None], dim=-1) <= local_radius_fraction*c["scene_scale_cm"][:, None]
    w = torch.where(near & mask, p, torch.zeros_like(p))
    w = w / w.sum(-1, keepdim=True).clamp_min(1e-30)
    return (pts*w[..., None]).sum(1)


class LossMeter:
    """Epoch means use separate denominators: labelled 3D samples and in/out views."""
    def __init__(self):
        self.sums={};self.counts={};self.weights={}
    def add(self,detail):
        self.weights=detail['weights']
        for term in self.weights:
            n=detail['inout_views'] if term=='inout' else detail['supervised_3d_samples']
            self.sums[term]=self.sums.get(term,0.)+detail[term]*n
            self.counts[term]=self.counts.get(term,0)+n
    def result(self):
        means={k:self.sums[k]/self.counts[k] if self.counts[k] else 0. for k in self.sums}
        total=sum(self.weights[k]*means[k] for k in means) if any(self.counts.values()) else None
        return dict(total=total,terms=means,counts=self.counts.copy(),weights=self.weights.copy(),angle_unit='radian')
