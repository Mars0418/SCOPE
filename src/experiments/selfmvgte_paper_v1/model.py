"""Paper equations, in physical metres. Channel widths are disclosed choices."""
import torch
from torch import nn
from torch.nn import functional as F
from cvgte.model import camera_project,sample_maps,target_distribution

class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.depth_encoder=nn.Sequential(nn.Conv1d(6,64,1),nn.ReLU(),nn.Conv1d(64,64,1),nn.ReLU())
        self.point_head=nn.Sequential(nn.Conv1d(2112,256,1),nn.ReLU(),nn.Conv1d(256,256,1),nn.ReLU(),nn.Conv1d(256,1,1))
        self.inout_head=nn.Sequential(nn.Linear(1025,128),nn.ReLU(),nn.Linear(128,1))

    def forward(self,x):
        points=x['query_xyz_m'].float()
        uv,z,valid=camera_project(points,x['K'],x['RT'],x['image_hw'])
        uv=torch.nan_to_num(uv,nan=-10.,posinf=10.,neginf=-10.)
        sem=sample_maps(x['semantic'].float(),uv)
        surface=sample_maps(x['depth_m'].float().unsqueeze(2),uv).squeeze(-1)
        valid=valid&torch.isfinite(surface)&(surface>0)&torch.isfinite(sem).all(-1)
        delta=torch.where(valid,(surface-z)/x['scene_scale_m'][:,None,None],0.)
        weights=torch.sigmoid((delta+.05)/.15)*valid
        mean=(sem*weights[...,None]).sum(1)/weights.sum(1).clamp_min(1e-8)[...,None]
        maximum=(sem*weights[...,None]).masked_fill(~valid[...,None],-torch.inf).amax(1)
        maximum=torch.where(torch.isfinite(maximum),maximum,0.)
        feature=torch.cat([mean,maximum,self.depth_encoder(delta).transpose(1,2)],-1)
        mask=valid.any(1)
        if not mask.any(-1).all():raise ValueError('sample_without_valid_candidate')
        logits=self.point_head(feature.transpose(1,2)).squeeze(1).masked_fill(~mask,-1e8)
        p=logits.softmax(-1)
        xyz=(points*p[...,None]).sum(1)
        learned=torch.sigmoid(self.inout_head((torch.cat([sem,delta[...,None]],-1)*p[:,None,:,None]*valid[...,None]).sum(2)).squeeze(-1))
        result=dict(probabilities=p,log_probabilities=logits.log_softmax(-1),gaze_xyz_m=xyz,
                    uv=uv,delta=delta,valid=valid,learned_inout_probability=learned)
        result.update(decode(result,x))
        return result

def decode(p,x,argmax=False):
    xyz=p['gaze_xyz_m']
    if argmax:
        xyz=x['query_xyz_m'].gather(1,p['probabilities'].argmax(-1)[:,None,None].expand(-1,1,3)).squeeze(1)
    uv,z,_=camera_project(xyz[:,None],x['K'],x['RT'],x['image_hw'])
    uv,z=uv.squeeze(2),z.squeeze(2)
    gate=(torch.sigmoid(10*uv)*torch.sigmoid(10*(1-uv))).prod(-1)*torch.sigmoid(10*z)
    return dict(gaze_xyz_m=xyz,reprojected_uv=uv,camera_z=z,
                inout_probability=p['learned_inout_probability']*gate)

def targets(p,x,y,mode):
    if mode=='pseudo':
        return target_distribution(p['uv'],p['delta'],p['valid'],y['pseudo_uv'],y['pseudo_location_valid'])
    assert mode=='gt3d'
    distance=(x['query_xyz_m']-y['target_xyz'][:,None]).square().sum(-1)
    mask=p['valid'].any(1)
    scores=-distance/(2*(.05*x['scene_scale_m'][:,None]).square())
    q=scores.masked_fill(~mask,-1e8).softmax(-1)*mask
    q=q/q.sum(-1,keepdim=True).clamp_min(1e-12)
    return q,y['target_valid'].bool()&mask.any(-1)

def loss(p,x,y,mode):
    q,good=targets(p,x,y,mode)
    each=(q*(q.clamp_min(1e-12).log()-p['log_probabilities'])).sum(-1)
    kl=each[good].mean() if good.any() else p['log_probabilities'].sum()*0
    m=y['pseudo_inout_valid'].bool()
    bce=F.binary_cross_entropy(p['inout_probability'][m].clamp(1e-6,1-1e-6),y['pseudo_inout'][m].float()) if m.any() else kl*0
    return 10*kl+bce,dict(kl=float(kl.detach()),inout_bce=float(bce.detach()),spatial_samples=int(good.sum()),
                        inout_views=int(m.sum()),supervised_samples=int((good|m.any(-1)).sum()))
