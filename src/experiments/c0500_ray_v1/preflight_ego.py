"""EgoBody C0500 GPU preflight (no checkpoint written): input contract, R6 forward/backward finiteness on train batches,
validation loss/metrics on val batches, test-batch decode, timing. python -m experiments.c0500_ray_v1.preflight_ego"""
import time,json,resource
import numpy as np,torch
from cvgte.uniform_decode import decode_prediction
from experiments.c0400_lossweight_v1.common import make_loss,make_run_epoch
from .common import *
from .data import Dataset,eval_target_eye
from . import model as _m
from . import egobody as eb
def main(variant):
    spec=VARIANTS[variant];res=dict(variant=variant,utc=now())
    tr,va,te=Dataset('EgoBody','wearer10',spec,'train'),Dataset('EgoBody','wearer10',spec,'val'),Dataset('EgoBody','wearer10',spec,'test',labels=False)
    ti,vi,xi=tr.usable_indices(),va.usable_indices(),te.usable_indices()
    res.update(rows={k:len(d.rows) for k,d in [('train',tr),('val',va),('test',te)]},usable={'train':len(ti),'val':len(vi),'test':len(xi)})
    assert res['rows']==eb.COUNTS,res['rows']
    x,y,ids=tr.batch(ti[:8],'cuda')
    shapes={k:list(v.shape) for k,v in x.items()};res['input_shapes']=shapes
    assert not {'target_xyz','inout','target_valid'}&set(x),'labels leaked into inputs'
    assert x['semantic'].shape[1:]==(6,1152,24,32) and x['depth_m'].shape[1]==6
    from .train import build;model,args=build(spec,42);model=model.cuda();opt=torch.optim.Adam(model.parameters(),lr=1e-4)
    run_epoch=make_run_epoch(make_loss(1.),1.)
    rng=np.random.default_rng(0);order=rng.permutation(ti)[:400];t=time.time()
    tr_stats=run_epoch(model,tr,order,opt);res['train_400']=dict(tr_stats,seconds=time.time()-t)
    assert all(torch.isfinite(p).all() for p in model.parameters())
    t=time.time()
    with torch.no_grad():va_stats=run_epoch(model,va,rng.permutation(vi)[:200])
    res['val_200']=dict(va_stats,seconds=time.time()-t)
    model.eval();n=0
    with torch.inference_mode():
        x,_,ids=te.batch(xi[:8],'cuda');p=model(x);g=decode_prediction(p,x,'global_mean')['gaze_xyz_m'].cpu().numpy()
        for j,i in enumerate(xi[:8]):
            T,E=eval_target_eye('EgoBody',te.rows[i]);assert T is not None and E is not None and np.isfinite(g[j]).all();n+=1
    res['test_decode_ok']=n;res['maxrss_gb']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20
    res['seconds_per_train_batch']=res['train_400']['seconds']/50;res['est_hours_per_epoch']=(len(ti)/8*res['seconds_per_train_batch']+len(vi)/8*res['val_200']['seconds']/25)/3600
    res['status']='passed';res=json.loads(json.dumps(res,default=lambda o:o.item() if hasattr(o,'item') else str(o)));write(OUT/f'inputs/EgoBody/preflight_{variant}.json',res);print(json.dumps(res,indent=1,default=str))
if __name__=='__main__':
    import sys;main(sys.argv[1] if len(sys.argv)>1 else 'R6')
