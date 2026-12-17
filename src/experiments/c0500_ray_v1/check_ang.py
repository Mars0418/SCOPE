"""R8-ang checks (CPU): R6 checkpoint and R8 (random init) outputs unchanged vs the pre-ang backup; angle_block with zero angle
embedding and cone=True reproduces the original block exactly; R8-ang forward/backward finite and angle_emb gets gradient; the
training entry (train.make loss path) builds. python -m experiments.c0500_ray_v1.check_ang"""
import importlib.util,sys,json
import torch
from .common import *
from .data import Dataset
from . import model as new
def old_module():
    p=OUT/'source_backup_20261103T1130/model.before_ang_20261105.py'
    spec=importlib.util.spec_from_file_location('experiments.c0500_ray_v1.model_pre_ang',p);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m);return m
def diff(a,b,x):
    pa,pb=a(x),b(x);return max(float((pa[k]-pb[k]).abs().max()) for k in ['gaze_xyz_m','log_probabilities','inout_probability'])
def main():
    torch.set_num_threads(2);res={};old=old_module()
    d=Dataset('GFIE','official',VARIANTS['R8'],'train');idx=d.usable_indices();x,y,_=d.batch(idx[:8],'cpu')
    ck=torch.load(OUT/'runs/GFIE/official/R6/seed42/best_loss.pt',map_location='cpu',weights_only=False)['state_dict']
    a,_=new.build(VARIANTS['R6'],42);b,_=old.build(VARIANTS['R6'],42);a.load_state_dict(ck);b.load_state_dict(ck);a.eval();b.eval()
    with torch.no_grad():res['R6_ckpt_maxdiff']=diff(a,b,x)
    a,_=new.build(VARIANTS['R8'],42);b,_=old.build(VARIANTS['R8'],42);b.load_state_dict(a.state_dict());a.eval();b.eval()
    with torch.no_grad():res['R8_new_vs_old_maxdiff']=diff(a,b,x)
    m,cfg=new.build(dict(VARIANTS['R8-ang'],angle_cone=True),42);r8,_=new.build(VARIANTS['R8'],42)
    sd=r8.state_dict();sd.update({k:v for k,v in m.state_dict().items() if k.startswith('angle_emb')});m.load_state_dict(sd);m.eval();r8.eval()
    with torch.no_grad():res['angle_block_zero_emb_with_cone_vs_R8_maxdiff']=diff(m,r8,x)
    assert res['R6_ckpt_maxdiff']==0. and res['R8_new_vs_old_maxdiff']==0. and res['angle_block_zero_emb_with_cone_vs_R8_maxdiff']<1e-5,res
    m,cfg=new.build(VARIANTS['R8-ang'],42);m.train();p=m(x)
    from .train import base_loss
    loss,det=base_loss(VARIANTS['R8-ang'],0.)(p,y,x,10.);loss.backward()
    res['R8ang_loss']=float(loss);res['R8ang_backward_finite']=all(q.grad is None or bool(torch.isfinite(q.grad).all()) for q in m.parameters())
    res['angle_emb_grad_abs_sum']=[float(e.weight.grad.abs().sum()) for e in m.angle_emb]
    res['config']={k:cfg.get(k) for k in ['angle_key','angle_cone','visibility_ramp','visibility_edge']}
    assert res['R8ang_backward_finite'] and min(res['angle_emb_grad_abs_sum'])>0
    write(OUT/'diag_ang_check.json',dict(res,utc=now()));print(json.dumps(res,indent=1))
if __name__=='__main__':main()
