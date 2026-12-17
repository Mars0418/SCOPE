"""Keep W1 GT2D ROI/surface targets exactly; depth is supervision-only."""
import torch
from torch.nn import functional as F
from .model import camera_project,sample_maps,self_supervised_loss
from .training import loss_parameters

@torch.no_grad()
def legacy_geometry(cache):
    points=cache["query_xyz_m"].float()
    uv,z,valid=camera_project(points,cache["K"],cache["RT"],cache["image_hw"])
    uv=torch.nan_to_num(uv,nan=-10.,posinf=10.,neginf=-10.)
    sem=sample_maps(cache["semantic"].float(),uv)
    surface=sample_maps(cache["depth_m"].unsqueeze(2),uv).squeeze(-1)
    valid=valid&torch.isfinite(surface)&(surface>0)&torch.isfinite(sem).all(-1)
    b,v,h,w=cache["depth_valid"].shape
    quality=F.grid_sample(cache["depth_valid"].float().reshape(b*v,1,h,w),
        (2*uv-1).reshape(b*v,1,-1,2),mode="nearest",align_corners=False).reshape(b,v,-1)
    valid=valid&(quality>.5)&cache["query_mask"][:,None,:]
    delta=(surface-z)/cache["scene_scale_m"][:,None,None]
    delta=torch.where(valid,delta,torch.zeros_like(delta))
    return dict(legacy_uv=uv,legacy_delta=delta,legacy_valid=valid)

def distribution_loss(prediction,labels,cache=None,**kwargs):
    # W7 RGB support may be broader, but must contain all legacy target support.
    if (labels["legacy_valid"]&~prediction["valid"]).any():
        raise ValueError("New scorer lost a legacy target-supported projection")
    for k in ("legacy_uv","legacy_delta","legacy_valid"):
        if labels[k].requires_grad:raise ValueError("Target geometry must be detached")
    p=dict(prediction,uv=labels["legacy_uv"],delta=labels["legacy_delta"],valid=labels["legacy_valid"])
    return self_supervised_loss(p,labels,**kwargs)

def run_epoch(model, dataset, indices, device, config, optimizer=None):
    model.train(optimizer is not None)
    batch_size = config['optimizer']['batch_size']
    totals = {'kl_sum': 0., 'bce_sum': 0., 'spatial_samples': 0, 'inout_views': 0,
              'supervised_samples': 0, 'samples': 0, 'skipped_batches': 0}
    for offset in range(0, len(indices), batch_size):
        batch_indices = indices[offset:offset + batch_size]
        cache, supervision, _ = dataset.batch(batch_indices, device)
        with torch.set_grad_enabled(optimizer is not None):
            prediction = model(cache)
            loss, detail = distribution_loss(prediction, supervision, cache, **loss_parameters(config))
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite real-data loss')
            ns, nv = int(detail['spatial_samples']), int(detail['inout_views'])
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                if int(detail['supervised_samples']):
                    loss.backward()
                    if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                        raise RuntimeError('Nonfinite real-data gradients')
                    optimizer.step()
                else:
                    totals['skipped_batches'] += 1
        totals['kl_sum'] += float(detail['kl']) * ns
        totals['bce_sum'] += float(detail['inout_bce']) * nv
        totals['spatial_samples'] += ns
        totals['inout_views'] += nv
        totals['supervised_samples'] += int(detail['supervised_samples'])
        totals['samples'] += len(batch_indices)
    totals['kl'] = totals.pop('kl_sum') / max(totals['spatial_samples'], 1)
    totals['inout_bce'] = totals.pop('bce_sum') / max(totals['inout_views'], 1)
    totals['loss'] = config.get('kl_weight', 10.) * totals['kl'] + totals['inout_bce']
    return totals


