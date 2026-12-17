"""C0400 loss-weight sweep: shared loss / epoch loop. Only the weights change: L = 10*KL + w_bce*BCE + lambda_dir*(1-cos aux)."""
import inspect,numpy as np,torch
from torch.nn import functional as F
from cvgte.evaluation import average_precision
from experiments.gaze_mixed400_best3d_v1 import run as r
W_KL=10.
ORIGINAL_LOSS=r.loss

def make_loss(w_bce):
    def loss(prediction,labels,cache,direction_weight):
        q,good=r.targets(labels,cache)
        each=(q*(q.clamp_min(1e-30).log()-prediction['log_probabilities'])).sum(-1)
        zero=prediction['log_probabilities'].sum()*0.
        kl=each[good].mean() if good.any() else zero
        gt=F.normalize(labels['target_xyz']-cache['eye_xyz'],dim=-1,eps=1e-8)
        directional=1-(prediction['auxiliary_direction']*gt).sum(-1).clamp(-1,1)
        direction=directional[good].mean() if good.any() else zero
        mask=labels['inout_valid'].bool()
        bce=F.binary_cross_entropy(prediction['inout_probability'][mask].clamp(1e-6,1-1e-6),
            labels['inout'][mask].float()) if mask.any() else zero
        value=W_KL*kl+direction_weight*direction if w_bce==0 else W_KL*kl+w_bce*bce+direction_weight*direction
        return value,dict(kl=kl.detach(),direction=direction.detach(),inout_bce=bce.detach(),spatial_samples=int(good.sum()),
            inout_views=int(mask.sum()),supervised_samples=int((good|mask.any(-1)).sum()))
    return loss

def _deg(a,b):
    return torch.rad2deg(torch.arccos((F.normalize(a,dim=-1,eps=1e-8)*F.normalize(b,dim=-1,eps=1e-8)).sum(-1).clamp(-1,1)))

def make_run_epoch(loss_fn,w_bce):
    """Same as gaze_mixed400_best3d_v1.run.run_epoch (batch 8, same order/skip logic) plus per-epoch validation angles."""
    def run_epoch(model,data,order,optimizer=None):
        model.train(optimizer is not None)
        totals=dict(kl_sum=0.,bce_sum=0.,direction_sum=0.,spatial_samples=0,inout_views=0,supervised_samples=0,samples=0,skipped_batches=0)
        d3,d2,il,isc,ang,aux=[],[],[],[],[],[]
        for start in range(0,len(order),8):
            indices=order[start:start+8];x,y,_=data.batch(indices,'cuda')
            with torch.set_grad_enabled(optimizer is not None):
                p=model(x);value,detail=loss_fn(p,y,x,data.spec['direction_weight'])
                if not torch.isfinite(value):raise RuntimeError('Nonfinite factorial loss')
                if optimizer is not None:
                    optimizer.zero_grad(set_to_none=True)
                    if detail['supervised_samples']:
                        value.backward()
                        if any(q.grad is not None and not torch.isfinite(q.grad).all() for q in model.parameters()):
                            raise RuntimeError('Nonfinite factorial gradient')
                        optimizer.step()
                    else:totals['skipped_batches']+=1
            if optimizer is None:
                with torch.no_grad():
                    m3=y['target_valid'].bool()
                    d3.extend(torch.linalg.vector_norm(p['gaze_xyz_m']-y['target_xyz'],dim=-1)[m3].cpu().tolist())
                    ang.extend(_deg(p['gaze_xyz_m']-x['eye_xyz'],y['target_xyz']-x['eye_xyz'])[m3].cpu().tolist())
                    aux.extend(_deg(p['auxiliary_direction'],y['target_xyz']-x['eye_xyz'])[m3].cpu().tolist())
                    m2=y['location_valid'].bool()
                    d2.extend(torch.linalg.vector_norm(p['reprojected_uv']-y['uv'],dim=-1)[m2].cpu().tolist())
                    mi=y['inout_valid'].bool()
                    il.extend(y['inout'][mi].cpu().tolist());isc.extend(p['inout_probability'][mi].cpu().tolist())
            totals['direction_sum']+=float(detail['direction'])*detail['spatial_samples']
            totals['kl_sum']+=float(detail['kl'])*detail['spatial_samples']
            totals['bce_sum']+=float(detail['inout_bce'])*detail['inout_views']
            for k in ['spatial_samples','inout_views','supervised_samples']:totals[k]+=detail[k]
            totals['samples']+=len(indices)
        totals['kl']=totals.pop('kl_sum')/max(1,totals['spatial_samples'])
        totals['inout_bce']=totals.pop('bce_sum')/max(1,totals['inout_views'])
        totals['direction']=totals.pop('direction_sum')/max(1,totals['spatial_samples'])
        totals['loss']=W_KL*totals['kl']+w_bce*totals['inout_bce']+data.spec['direction_weight']*totals['direction']
        totals['weights']=dict(kl=W_KL,bce=w_bce,direction=data.spec['direction_weight'])
        totals['input_samples']=len(data.rows);totals['input_abstentions']=len(data.rows)-len(order)
        if optimizer is None:
            totals.update(distance_3d_cm=float(np.mean(d3)) if d3 else None,distance_2d_normalized=float(np.mean(d2)) if d2 else None,
                inout_ap=average_precision(il,isc) if il else None,localization_metric_samples=len(d3),
                angle_deg_input_eye=float(np.mean(ang)) if ang else None,aux_angle_deg_input_eye=float(np.mean(aux)) if aux else None)
        return totals
    return run_epoch

STOP_OLD="        if bad>=10:break\n"
STOP_NEW=("        if bad>=10 and history[-1]['epoch']-min(history,key=lambda h:h['val']['loss'])['epoch']>=10:break\n")
def patch_train():
    """r.train unchanged except early stop also waits >=10 epochs past the best validation total loss (covers best_loss.pt)."""
    src=inspect.getsource(r.train);assert src.count(STOP_OLD)==1;src=src.replace(STOP_OLD,STOP_NEW)
    exec(compile(src,'lw_train','exec'),r.__dict__)

def val_kl_best_epoch(history):
    h=[e for e in history if 'train' in e];return min(h,key=lambda e:e['val']['kl'])['epoch']
