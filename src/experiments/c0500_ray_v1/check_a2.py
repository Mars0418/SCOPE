"""A2 checks (CPU): R8 rule (R6r spec, random init) and R6 checkpoint unchanged vs the pre-A2 backup; R8-A2 == R8 at initialisation
(zero-initialised projection); R8-A2 forward/backward finite, roi_proj receives gradient. python -m experiments.c0500_ray_v1.check_a2"""
import importlib.util,sys,json
import torch
from .common import *
from .data import Dataset
from . import model as new
def old_module():
    p=OUT/'source_backup_20261103T1130/model.before_a2_20261105.py'
    spec=importlib.util.spec_from_file_location('experiments.c0500_ray_v1.model_pre_a2',p);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m);return m
def diff(a,b,x):
    pa,pb=a(x),b(x);return max(float((pa[k]-pb[k]).abs().max()) for k in ['gaze_xyz_m','log_probabilities','inout_probability'])
def main():
    torch.set_num_threads(2);res={};old=old_module()
    g=Dataset('GFIE','official',VARIANTS['R6'],'test',labels=False);gi=g.usable_indices();x,_,_=g.batch(gi[:8],'cpu')
    ck=torch.load(OUT/'runs/GFIE/official/R6/seed42/best_loss.pt',map_location='cpu',weights_only=False)['state_dict']
    a,_=new.build(VARIANTS['R6'],42);b,_=old.build(VARIANTS['R6'],42);a.load_state_dict(ck);b.load_state_dict(ck);a.eval();b.eval()
    with torch.no_grad():res['R6_ckpt_maxdiff']=diff(a,b,x)
    s8=dict(VARIANTS['R8'],pool='ray');sa=dict(VARIANTS['R8-A2'],pool='ray')
    a,_=new.build(s8,42);b,_=old.build(s8,42);b.load_state_dict(a.state_dict());a.eval();b.eval()
    with torch.no_grad():res['R8_new_vs_old_maxdiff']=diff(a,b,x)
    m,cfg=new.build(sa,42);r8,_=new.build(s8,42);m.eval();r8.eval()
    with torch.no_grad():res['R8A2_init_vs_R8_maxdiff']=diff(m,r8,x)
    assert res['R6_ckpt_maxdiff']==0. and res['R8_new_vs_old_maxdiff']==0. and res['R8A2_init_vs_R8_maxdiff']==0.,res
    d=Dataset('GFIE','official',sa,'train');idx=d.usable_indices();x,y,_=d.batch(idx[:8],'cpu')
    m.train();p=m(x);(-(p['log_probabilities']*p['probabilities'].detach()).sum()+p['auxiliary_direction'].sum()).backward()
    res['R8A2_backward_finite']=all(q.grad is None or bool(torch.isfinite(q.grad).all()) for q in m.parameters())
    res['roi_proj_grad_abs_sum']=float(m.roi_proj.weight.grad.abs().sum());res['config']={k:cfg.get(k) for k in ['roi_radii','roi_depth','visibility_ramp','visibility_edge']}
    assert res['R8A2_backward_finite'] and res['roi_proj_grad_abs_sum']>0
    write(OUT/'diag_a2_check.json',dict(res,utc=now()));print(json.dumps(res,indent=1))
if __name__=='__main__':main()
