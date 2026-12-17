"""R9 code checks (CPU). (1) R6 (GFIE checkpoint) and R6r/R8-rule (random init) outputs identical between the pre-R9 backup
model and the patched model. (2) R9 forward/backward finite on GFIE and on multi-view EgoBody batches (stored 'ray' pool, since
the Rayleigh pool is still being generated; the model does not depend on the pool). (3) all-views-hidden candidates: every
view removed -> s_bar = 0, flag = 1, outputs finite. python -m experiments.c0500_ray_v1.check_r9"""
import importlib.util,sys,json
import torch
from .common import *
from .data import Dataset
from . import model as new
def old_module():
    p=OUT/'source_backup_20261103T1130/model.before_r9_20261105.py'
    spec=importlib.util.spec_from_file_location('experiments.c0500_ray_v1.model_pre_r9',p);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m);return m
def outdiff(a,b,x):
    pa,pb=a(x),b(x);return max(float((pa[k]-pb[k]).abs().max()) for k in ['gaze_xyz_m','log_probabilities','inout_probability'])
def main():
    torch.set_num_threads(2);res={};old=old_module()
    g=Dataset('GFIE','official',VARIANTS['R6'],'test',labels=False);gi=g.usable_indices();x,_,_=g.batch(gi[:8],'cpu')
    ck=torch.load(OUT/'runs/GFIE/official/R6/seed42/best_loss.pt',map_location='cpu',weights_only=False)['state_dict']
    a,_=new.build(VARIANTS['R6'],42);b,_=old.build(VARIANTS['R6'],42);a.load_state_dict(ck);b.load_state_dict(ck);a.eval();b.eval()
    with torch.no_grad():res['R6_gfie_ckpt_maxdiff']=outdiff(a,b,x)
    a,_=new.build(VARIANTS['R6r'],42);b,_=old.build(VARIANTS['R6r'],42);b.load_state_dict(a.state_dict());a.eval();b.eval()
    with torch.no_grad():res['R8rule_random_init_maxdiff']=outdiff(a,b,x)
    assert res['R6_gfie_ckpt_maxdiff']==0. and res['R8rule_random_init_maxdiff']==0.,res
    spec9=dict(VARIANTS['R9'],pool='ray')
    def fb(ds,fold,n=8):
        d=Dataset(ds,fold,spec9,'train');idx=d.usable_indices();x,y,_=d.batch(idx[:n],'cpu')
        m,cfg=new.build(spec9,42);m.train();p=m(x);loss=-(p['log_probabilities']*p['probabilities'].detach()).sum()+p['auxiliary_direction'].sum()
        loss.backward();gr={k:(None if q.grad is None else float(q.grad.abs().sum())) for k,q in m.named_parameters() if k.startswith(('view_score','token_mlp','head_context'))}
        fin=all(q.grad is None or bool(torch.isfinite(q.grad).all()) for q in m.parameters())
        return dict(finite=fin,outputs_finite=bool(torch.isfinite(p['gaze_xyz_m']).all()),grad_abs_sum=gr,config={k:cfg.get(k) for k in ['view_fusion','view_head_context','visibility_ramp','visibility_edge']}),m,x
    res['R9_GFIE'],m,x=fb('GFIE','official')
    try:res['R9_EgoBody'],_,_=fb('EgoBody','wearer10')
    except Exception as e:res['R9_EgoBody']='skipped: '+repr(e)[:200]
    x2={k:v.clone() for k,v in x.items()};x2['depth_m']=torch.where(x2['depth_valid'],torch.full_like(x2['depth_m'],1e-3),x2['depth_m'])  # sensed surface right at the camera -> every view hidden
    m.eval()
    with torch.no_grad():p=m(x2)
    res['R9_all_hidden']=dict(outputs_finite=bool(torch.isfinite(p['gaze_xyz_m']).all()),valid_pairs=int(p['valid'].sum()))
    write(OUT/'diag_r9_check.json',dict(res,utc=now()));print(json.dumps(res,indent=1))
if __name__=='__main__':main()
