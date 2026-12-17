"""(1) R6 regression: patched model.py == pre-ramp backup on GFIE R6 seed42 best_loss checkpoint (CPU, 3 test batches).
(2) R6r forward/backward finite. (3) Input-only GFIE test statistics of the visibility rules: current step (r>3%S), the
R6r ramp (w=0 for r>5%S, 0<w<1 for 1%<r<=5%S) and a 3x3 edge check (r computed against the deepest valid surface pixel of
the 3x3 raster neighbourhood). python -m experiments.c0500_ray_v1.check_ramp"""
import importlib.util,json,sys
import numpy as np,torch
from torch.nn import functional as F
from cvgte.model import camera_project
from cvgte.model_xyz_geometry import sample_maps
from .common import *
from .data import Dataset
from . import model as new
def old_module():
    p=OUT/'source_backup_20261103T1130/model.before_ramp_20261105.py'
    spec=importlib.util.spec_from_file_location('experiments.c0500_ray_v1.model_old',p);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m);return m
def main():
    res={};torch.set_num_threads(2)
    d=Dataset('GFIE','official',VARIANTS['R6'],'test',labels=False);idx=d.usable_indices()
    ck=torch.load(OUT/'runs/GFIE/official/R6/seed42/best_loss.pt',map_location='cpu',weights_only=False)['state_dict']
    a,_=new.build(VARIANTS['R6'],42);b,_=old_module().build(VARIANTS['R6'],42);a.load_state_dict(ck);b.load_state_dict(ck);a.eval();b.eval()
    diff=0.
    with torch.no_grad():
        for s in [0,8,16]:
            x,_,_=d.batch(idx[s:s+8],'cpu');pa,pb=a(x),b(x);diff=max(diff,float((pa['gaze_xyz_m']-pb['gaze_xyz_m']).abs().max()),float((pa['log_probabilities']-pb['log_probabilities']).abs().max()))
    res['R6_regression_max_abs_diff']=diff;assert diff==0.,diff
    m,_=new.build(VARIANTS['R6r'],42);m.train();x,_,_=d.batch(idx[:8],'cpu');p=m(x);(p['log_probabilities'].exp()*p['log_probabilities']).sum().backward()
    res['R6r_backward_finite']=all(q.grad is None or torch.isfinite(q.grad).all().item() for q in m.parameters())
    tot=dict(pairs=0,step3=0,ramp_zero=0,ramp_partial=0,edge_step3=0,edge_ramp_zero=0,edge_ramp_partial=0)
    for s in range(0,len(idx),8):
        x,_,_=d.batch(idx[s:s+8],'cpu');pts=x['query_xyz_m'].float();mask=x['query_mask'].bool()
        uv,z,valid=camera_project(pts,x['K'],x['RT'],x['image_hw']);uv=torch.nan_to_num(uv,nan=-10.,posinf=10.,neginf=-10.);valid=valid&mask[:,None]
        D=x['depth_m'].float();Dv=x['depth_valid'].float();S=x['scene_scale_m'].float()[:,None,None]
        surf=sample_maps(D[:,:,None],uv).squeeze(-1);b_,v,h,w=Dv.shape
        q=F.grid_sample(Dv.reshape(b_*v,1,h,w),(2*uv-1).reshape(b_*v,1,-1,2),mode='nearest',align_corners=False).reshape(b_,v,-1)
        tr=valid&(q>.5)&torch.isfinite(surf)&(surf>0);r=torch.where(tr,(z-surf)/S,torch.zeros_like(z))
        Dmax=F.max_pool2d((D*Dv).reshape(b_*v,1,h,w),3,1,1).reshape(b_,v,h,w)   # deepest valid surface in 3x3
        sm=F.grid_sample(Dmax.reshape(b_*v,1,h,w),(2*uv-1).reshape(b_*v,1,-1,2),mode='nearest',align_corners=False).reshape(b_,v,-1)
        re=torch.where(tr&(sm>0),(z-sm)/S,torch.zeros_like(z))
        tot['pairs']+=int(valid.sum())
        for k,rr in [('',r),('edge_',re)]:
            tot[k+'step3']+=int((rr>.03).sum());tot[k+'ramp_zero']+=int((rr>.05).sum());tot[k+'ramp_partial']+=int(((rr>.01)&(rr<=.05)).sum())
    res['gfie_test_ray_pairs']={k:(v if k=='pairs' else dict(n=v,frac=v/tot['pairs'])) for k,v in tot.items()}
    write(OUT/'diag_hardmask/GFIE_ramp_edge_check.json',dict(res,utc=now()));print(json.dumps(res,indent=1))
if __name__=='__main__':main()
