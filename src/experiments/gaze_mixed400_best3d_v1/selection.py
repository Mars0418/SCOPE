"""3D checkpoint and early-stop decision, independent of training loss."""
import math

METRIC='validation_global_mean_distance_3d_cm'

def advance(validation,best,bad):
    value=validation.get('distance_3d_cm')
    if validation.get('localization_metric_samples',0)<=0 or value is None:
        raise ValueError('Validation requires at least one usable sample with valid 3D GT')
    value=float(value)
    if not math.isfinite(value) or value<0:
        raise ValueError('Validation 3D error must be finite and nonnegative')
    improved=value<best
    return dict(value=value,improved=improved,best=value if improved else best,bad=0 if improved else bad+1)

def verify_cases():
    # Loss improves monotonically but 3D is best at epoch2, tying again at epoch3.
    history=[dict(loss=10.,distance_3d_cm=6.,localization_metric_samples=215),
             dict(loss=9.,distance_3d_cm=4.,localization_metric_samples=215),
             dict(loss=8.,distance_3d_cm=4.,localization_metric_samples=215),
             dict(loss=7.,distance_3d_cm=5.,localization_metric_samples=215)]
    best=float('inf');bad=0;chosen=None
    for epoch,v in enumerate(history,1):
        r=advance(v,best,bad);best,bad=r['best'],r['bad']
        if r['improved']:chosen=epoch
    assert chosen==2 and bad==2
    # Resume from the saved selection state; ties count as no improvement.
    saved=dict(best=best,bad=bad)
    for i in range(8):
        r=advance(history[-1],saved['best'],saved['bad']);saved=dict(best=r['best'],bad=r['bad'])
    assert saved==dict(best=4.,bad=10)
    r=advance(dict(history[0],loss=1000.,distance_3d_cm=3.),best,bad)
    assert r['improved'] and r['best']==3. and r['bad']==0
    for value,count in [(None,215),(float('nan'),215),(float('inf'),215),(-1.,215),(0.,0)]:
        try:advance(dict(distance_3d_cm=value,localization_metric_samples=count),best,bad)
        except ValueError:pass
        else:raise AssertionError((value,count))
    return dict(status='passed',best_epoch=chosen,loss_best_epoch=4,ties_keep_earlier=True,
        early_stop_bad_epochs=10,resume_preserves_selection=True,invalid_metrics_rejected=True)
