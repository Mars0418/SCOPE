"""Calibrated candidate fusion. Frozen images/priors; true GT enters loss only."""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import roi_align
from .model_xyz import INPUT_KEYS as DIRECT_KEYS, normalized_projection, direct_xyz_loss

INPUT_KEYS = DIRECT_KEYS + ('heatmap', 'inout_probability', 'prior_valid',
    'candidate_xyz', 'candidate_surface', 'depth', 'depth_valid', 'depth_confidence')

def project_candidates(points, inputs, epsilon=.001):
    origin, scale = inputs['world_origin'].float(), inputs['world_scale'].float()
    normalized = (points.float() - origin[:, None]) / scale[:, None, None]
    RT = inputs['RT'].float()
    translation = (torch.einsum('bvij,bj->bvi', RT[..., :3], origin) + RT[..., 3]) / scale[:, None, None]
    camera = torch.einsum('bvij,bqj->bvqi', RT[..., :3], normalized) + translation[:, :, None]
    z = camera[..., 2]
    homogeneous = torch.einsum('bvij,bvqj->bvqi', inputs['K'].float(), camera)
    uv = homogeneous[..., :2] / z.clamp_min(epsilon)[..., None]
    hw = inputs['image_hw'].float()
    uv = uv / torch.stack((hw[..., 1], hw[..., 0]), -1)[:, :, None]
    in_frame = (z > 0) & (uv >= 0).all(-1) & (uv < 1).all(-1)
    return uv, z, in_frame

def sample_maps(maps, uv):
    b, v, f, h, w = maps.shape
    if maps.requires_grad:
        # CUDA grid_sample backward is nondeterministic. Fixed coordinates allow
        # exactly equivalent four-neighbour gather with deterministic torch gather.
        x=uv[...,0].float()*w-.5; y=uv[...,1].float()*h-.5
        x=x.clamp(-100*w,100*w);y=y.clamp(-100*h,100*h)
        x0=x.floor();y0=y.floor();dx=x-x0;dy=y-y0
        flat=maps.float().reshape(b*v,f,h*w)
        result=maps.new_zeros((b*v,f,uv.shape[-2]),dtype=torch.float32)
        for ox,oy,weight in ((0,0,(1-dx)*(1-dy)),(1,0,dx*(1-dy)),(0,1,(1-dx)*dy),(1,1,dx*dy)):
            ix=x0.long()+ox;iy=y0.long()+oy
            inside=(ix>=0)&(ix<w)&(iy>=0)&(iy<h)
            index=(iy.clamp(0,h-1)*w+ix.clamp(0,w-1)).reshape(b*v,1,-1).expand(-1,f,-1)
            gathered=torch.gather(flat,2,index)
            result=result+gathered*(weight*inside).reshape(b*v,1,-1)
        return result.transpose(-1,-2).reshape(b,v,-1,f)
    grid = (uv.float() * 2 - 1).clamp(-100, 100).reshape(b*v, -1, 1, 2)
    result = F.grid_sample(maps.float().reshape(b*v, f, h, w), grid,
        mode='bilinear', padding_mode='zeros', align_corners=False)
    return result.squeeze(-1).transpose(-1, -2).reshape(b, v, -1, f)

def sample_depth_maps(maps,uv):
    """Depth K/unprojection uses integer pixel centers, unlike patch/heat grids."""
    shifted=uv+uv.new_tensor([.5/maps.shape[-1],.5/maps.shape[-2]])
    return sample_maps(maps,shifted)

class MultiViewGeometryDecoder(nn.Module):
    def __init__(self, semantic_dim=1024, dimension=256, heads=8, decoder_layers=3, dropout=.1):
        super().__init__()
        self.arguments = dict(semantic_dim=semantic_dim, dimension=dimension, heads=heads,
            decoder_layers=decoder_layers, dropout=dropout)
        self.feature_projection = nn.Conv2d(semantic_dim, dimension, 1)
        self.head_projection = nn.Linear(semantic_dim, dimension)
        self.box_encoder = nn.Sequential(nn.Linear(5, dimension), nn.GELU(), nn.Linear(dimension, dimension))
        self.missing_head = nn.Parameter(torch.zeros(1, 1, dimension))
        # uv/z/in-frame, normalized camera center, observation direction,
        # heat/inout/prior-valid, depth residual/depth-valid/conf/occlusion/weight = 18.
        self.geometry_encoder = nn.Sequential(nn.Linear(18, dimension), nn.GELU(), nn.Linear(dimension, dimension))
        self.view_fusion = nn.Sequential(nn.LayerNorm(dimension), nn.Linear(dimension, dimension), nn.GELU())
        self.view_score = nn.Linear(dimension, 1)
        self.candidate_encoder = nn.Sequential(nn.Linear(4, dimension), nn.GELU(), nn.Linear(dimension, dimension))
        self.candidate_fusion = nn.Sequential(nn.Linear(dimension*2, dimension), nn.GELU(), nn.LayerNorm(dimension))
        layer = nn.TransformerDecoderLayer(dimension, heads, dimension*4, dropout,
            activation='gelu', batch_first=True, norm_first=True)
        self.cross_candidate = nn.TransformerDecoder(layer, decoder_layers, nn.LayerNorm(dimension))
        self.gaze_query = nn.Parameter(torch.randn(1, 1, dimension)*.02)
        self.score_head = nn.Sequential(nn.Linear(dimension*2, dimension), nn.GELU(), nn.Linear(dimension, 1))
        self.inout_head = nn.Sequential(nn.Linear(dimension*2, 128), nn.GELU(), nn.Linear(128, 1))

    def forward(self, inputs):
        if set(INPUT_KEYS)-set(inputs):
            raise ValueError('Missing geometry inputs: '+str(sorted(set(INPUT_KEYS)-set(inputs))))
        if set(inputs)-set(INPUT_KEYS):
            raise ValueError('Unexpected geometry inputs (GT/eyes are forbidden): '+str(sorted(set(inputs)-set(INPUT_KEYS))))
        semantic = inputs['semantic'].detach().float()
        b, v, f, h, w = semantic.shape
        valid = inputs['view_valid'].bool()
        if not valid.any(-1).all():
            raise ValueError('At least one view required')
        points = inputs['candidate_xyz'].detach().float()
        uv, z, in_frame = project_candidates(points, inputs)
        grids = self.feature_projection(semantic.reshape(b*v, f, h, w)).reshape(b,v,-1,h,w)
        sampled = sample_maps(grids, uv) * in_frame[..., None]
        boxes = inputs['head_bbox'].float()
        head_valid = inputs['head_valid'].bool() & valid
        indices = torch.arange(b*v, device=semantic.device, dtype=torch.float32)[:, None]
        scaled = boxes.reshape(-1,4)*boxes.new_tensor([w,h,w,h])
        roi = roi_align(semantic.reshape(b*v,f,h,w), torch.cat((indices,scaled),-1), (3,3),
            sampling_ratio=2, aligned=True).mean((-1,-2)).reshape(b,v,f)
        box_values = torch.cat(((boxes[...,:2]+boxes[...,2:])/2, boxes[...,2:]-boxes[...,:2],
            head_valid[...,None].float()),-1)
        head = self.head_projection(roi*head_valid[...,None]) + self.box_encoder(box_values)
        head = head + (~head_valid)[...,None]*self.missing_head
        prior_valid = inputs['prior_valid'].bool() & valid
        heat = sample_maps(inputs['heatmap'].detach().float()[:,:,None], uv).squeeze(-1)
        heat = heat*prior_valid[...,None]*in_frame
        io = inputs['inout_probability'].detach().float()*prior_valid
        depth = sample_depth_maps(inputs['depth'].detach().float()[:,:,None], uv).squeeze(-1)
        dvalid = sample_depth_maps(inputs['depth_valid'].float()[:,:,None], uv).squeeze(-1) > .95
        dvalid = dvalid & in_frame & (depth>0) & torch.isfinite(depth)
        conf = sample_depth_maps(inputs['depth_confidence'].float()[:,:,None], uv).squeeze(-1)
        conf = torch.where(dvalid, conf.clamp(0,1), torch.zeros_like(conf))
        residual = torch.where(dvalid, z-depth, torch.zeros_like(z)).clamp(-8,8)
        tolerance = .03*depth.clamp_min(.01)
        occlusion = torch.where(dvalid, torch.sigmoid((residual-tolerance)/(.05*depth.clamp_min(.01))), torch.zeros_like(z))
        weight = 1-.5*occlusion*conf  # Missing/unreliable depth means weight 1; never excludes a point.
        rotation = inputs['RT'][...,:3].float()
        centers = -torch.einsum('bvji,bvj->bvi',rotation, inputs['RT'][...,3].float())
        centers = (centers-inputs['world_origin'][:,None])/inputs['world_scale'][:,None,None]
        normalized = (points-inputs['world_origin'][:,None])/inputs['world_scale'][:,None,None]
        direction = F.normalize(normalized[:,None]-centers[:,:,None],dim=-1)
        q = points.shape[1]
        geometry = torch.cat((uv.clamp(-8,8), z.clamp(-8,8)[...,None], in_frame[...,None].float(),
            centers[:,:,None].expand(-1,-1,q,-1), direction, heat[...,None],
            io[:,:,None,None].expand(-1,-1,q,-1), prior_valid[:,:,None,None].expand(-1,-1,q,-1).float(),
            residual[...,None], dvalid[...,None].float(), conf[...,None], occlusion[...,None],
            weight[...,None]),-1)
        tokens = self.view_fusion(sampled + head[:,:,None] + self.geometry_encoder(geometry))
        view_logits = self.view_score(tokens).squeeze(-1) + weight.clamp_min(.1).log()
        view_logits = view_logits.masked_fill(~valid[:,:,None], -1e4)
        weights = view_logits.softmax(1)
        pooled = (tokens*weights[...,None]).sum(1)
        maximum = tokens.masked_fill(~valid[:,:,None,None], -1e4).amax(1)
        candidates = self.candidate_fusion(torch.cat((pooled,maximum),-1))
        candidates = candidates + self.candidate_encoder(torch.cat((normalized,
            inputs['candidate_surface'].float()[...,None]),-1))
        query = self.cross_candidate(self.gaze_query.expand(b,-1,-1),candidates).squeeze(1)
        logits = self.score_head(torch.cat((candidates,query[:,None].expand(-1,q,-1)),-1)).squeeze(-1)
        probabilities = logits.softmax(-1)
        xyz = torch.einsum('bq,bqj->bj',probabilities,points)
        map_xyz = points[torch.arange(b,device=points.device),logits.argmax(-1)]
        inout = self.inout_head(torch.cat((query[:,None].expand(-1,v,-1),head),-1)).squeeze(-1)
        reprojection, output_z = normalized_projection(xyz,inputs)
        variance = (probabilities*((points-xyz[:,None])/inputs['world_scale'][:,None,None]).square().sum(-1)).sum(-1)
        return dict(gaze_xyz=xyz,gaze_xyz_m=xyz,inout_logits=inout,inout_probability=inout.sigmoid(),
            reprojected_uv=reprojection,normalized_camera_z=output_z,probabilities=probabilities,
            candidate_logits=logits,candidate_uv=uv,candidate_z=z,candidate_xyz=points,
            map_xyz=map_xyz,posterior_variance=variance,
            mean_to_candidate=(points-xyz[:,None]).norm(dim=-1).amin(-1),
            coordinate_unit='raw_calibration_unit')

def geometry_distribution_loss(prediction,labels,beta=.01,front_weight=.1,
    distribution_weight=.25,distribution_sigma=.025):
    main,detail = direct_xyz_loss(prediction,labels,beta=beta,front_weight=front_weight)
    mask = labels['location_valid'].bool()
    count = mask.sum(-1)
    usable = count>0
    # Only loss reads GT. Mean error over valid views; no depth/pseudo ROI target.
    error = (prediction['candidate_uv'].detach()-labels['uv'][:,:,None].float()).clamp(-100,100).square().mean(-1)
    error = error + F.relu(.01-prediction['candidate_z'].detach()).clamp_max(100).square()
    energy = (error*mask[:,:,None]).sum(1)/count.clamp_min(1)[:,None]
    energy = torch.nan_to_num(energy,nan=1e4,posinf=1e4,neginf=1e4)
    log_target = -(energy-energy.amin(-1,keepdim=True))/(2*distribution_sigma**2)
    target = log_target.softmax(-1).detach()
    ce = -(target*prediction['candidate_logits'].float().log_softmax(-1)).sum(-1)
    dist = ce[usable].mean() if usable.any() else prediction['gaze_xyz'].sum()*0
    entropy = -(target*target.clamp_min(1e-12).log()).sum(-1)
    detail.update(distribution_ce=dist.detach(), target_entropy=entropy[usable].mean().detach() if usable.any() else dist.detach(),
        candidate_min_energy=energy.amin(-1)[usable].mean().detach() if usable.any() else dist.detach())
    return main+distribution_weight*dist,detail
