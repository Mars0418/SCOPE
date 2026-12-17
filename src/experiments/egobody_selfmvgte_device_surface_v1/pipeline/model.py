"""Five-view Self-MVGTE paper-v2 decoder with explicitly masked camera slots.

Device-position eye is an input proxy. Surface-intersection targets are only
consumed by loss/evaluation; no target is read by forward or candidate creation.
"""
import torch
from torch import nn
from torch.nn import functional as F
from cvgte.model import camera_project, sample_maps
from experiments.selfmvgte_reproduce_v1.gat_loso_objective import target_distribution

DECODE_MODES = ('global_mean', 'argmax', 'local_mean')

class Decoder(nn.Module):
    def __init__(self, n_views=5):
        super().__init__()
        self.n_views = int(n_views)
        self.depth_encoder = nn.Sequential(nn.Conv1d(self.n_views,64,1),nn.ReLU(),nn.Conv1d(64,64,1),nn.ReLU())
        self.point_head = nn.Sequential(nn.Conv1d(2112,256,1),nn.ReLU(),nn.Conv1d(256,256,1),nn.ReLU(),nn.Conv1d(256,1,1))
        self.inout_head = nn.Sequential(nn.Linear(1025,128),nn.ReLU(),nn.Linear(128,1))

    def forward(self, x):
        points = x['query_xyz_m'].float()
        if x['semantic'].shape[1] != self.n_views:
            raise ValueError('camera_slot_count_mismatch')
        available = x['view_available'].bool()
        uv,z,valid = camera_project(points,x['K'],x['RT'],x['image_hw'])
        uv = torch.nan_to_num(uv,nan=-10.,posinf=10.,neginf=-10.)
        sem = sample_maps(x['semantic'].float(),uv)
        surface = sample_maps(x['depth_m'].float().unsqueeze(2),uv).squeeze(-1)
        valid = valid & available[...,None] & torch.isfinite(surface) & (surface>0) & torch.isfinite(sem).all(-1)
        sem = torch.nan_to_num(sem)
        scale = x['scene_scale_m'].float().reshape(-1,1,1)
        if not (torch.isfinite(scale)&(scale>0)).all():
            raise ValueError('invalid_scene_scale')
        delta = torch.where(valid,(surface-z)/scale,0.)
        weights = torch.sigmoid((delta+.05)/.15)*valid
        mean = (sem*weights[...,None]).sum(1)/weights.sum(1).clamp_min(1e-8)[...,None]
        maximum = (sem*weights[...,None]).masked_fill(~valid[...,None],-torch.inf).amax(1)
        maximum = torch.where(torch.isfinite(maximum),maximum,0.)
        feature = torch.cat([mean,maximum,self.depth_encoder(delta).transpose(1,2)],-1)
        mask = valid.any(1)
        if not mask.any(-1).all():
            raise ValueError('sample_without_valid_candidate')
        logits = self.point_head(feature.transpose(1,2)).squeeze(1).masked_fill(~mask,-1e8)
        prob = logits.softmax(-1)
        xyz = (points*prob[...,None]).sum(1)
        pooled = (torch.cat([sem,delta[...,None]],-1)*prob[:,None,:,None]*valid[...,None]).sum(2)
        learned = torch.sigmoid(self.inout_head(pooled).squeeze(-1))*available
        result = dict(probabilities=prob,log_probabilities=logits.log_softmax(-1),gaze_xyz_m=xyz,
                      uv=uv,delta=delta,valid=valid,learned_inout_probability=learned)
        result.update(decode(result,x,'global_mean'))
        return result

def decode(pred,x,mode='global_mean',argmax=None):
    if argmax is not None:
        mode = 'argmax' if argmax else 'global_mean'
    if mode not in DECODE_MODES:
        raise ValueError('unknown_decode:'+str(mode))
    points = x['query_xyz_m'].float()
    prob = pred['probabilities']
    xyz = (points*prob[...,None]).sum(1)
    if mode != 'global_mean':
        peak = points.gather(1,prob.argmax(-1)[:,None,None].expand(-1,1,3)).squeeze(1)
        if mode == 'argmax':
            xyz = peak
        else:
            radius = .02*x['scene_scale_m'].float().reshape(-1,1)
            local = torch.linalg.vector_norm(points-peak[:,None],dim=-1) <= radius
            weights = prob*local
            weights = weights/weights.sum(-1,keepdim=True).clamp_min(1e-12)
            xyz = (points*weights[...,None]).sum(1)
    uv,z,_ = camera_project(xyz[:,None],x['K'],x['RT'],x['image_hw'])
    uv,z = uv.squeeze(2),z.squeeze(2)
    gate = (torch.sigmoid(10*uv)*torch.sigmoid(10*(1-uv))).prod(-1)*torch.sigmoid(10*z)
    return dict(gaze_xyz_m=xyz,reprojected_uv=uv,camera_z=z,
                inout_probability=pred['learned_inout_probability']*gate*x['view_available'].bool())

def targets(pred,x,y,mode):
    if mode == 'pseudo':
        return target_distribution(pred['uv'],pred['delta'],pred['valid'],y['pseudo_uv'],
                                   y['pseudo_location_valid'].bool() & x['view_available'].bool())
    if mode != 'gt3d':
        raise ValueError('unknown_supervision:'+str(mode))
    distance = (x['query_xyz_m'].float()-y['target_xyz'].float()[:,None]).square().sum(-1)
    mask = pred['valid'].any(1)
    sigma = .05*x['scene_scale_m'].float().reshape(-1,1)
    scores = -distance/(2*sigma.square())
    q = scores.masked_fill(~mask,-1e8).softmax(-1)*mask
    q = q/q.sum(-1,keepdim=True).clamp_min(1e-12)
    return q,y['target_valid'].bool() & mask.any(-1)

def loss(pred,x,y,mode):
    q,good = targets(pred,x,y,mode)
    each = (q*(q.clamp_min(1e-12).log()-pred['log_probabilities'])).sum(-1)
    kl = each[good].mean() if good.any() else pred['log_probabilities'].sum()*0
    mask = y['pseudo_inout_valid'].bool() & x['view_available'].bool()
    bce = F.binary_cross_entropy(pred['inout_probability'][mask].clamp(1e-6,1-1e-6),y['pseudo_inout'][mask].float()) if mask.any() else kl*0
    return 10*kl+bce,dict(kl=float(kl.detach()),inout_bce=float(bce.detach()),spatial_samples=int(good.sum()),
                         inout_views=int(mask.sum()),supervised_samples=int((good|mask.any(-1)).sum()))
