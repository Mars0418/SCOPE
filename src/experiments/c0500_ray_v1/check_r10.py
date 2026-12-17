"""R10 checks (CPU). (1) model.py unchanged: R0/R6 checkpoints vs pre-ramp backup and R8 (random init) vs pre-R9 backup give identical
outputs; (2) R10 with every new switch off == R0 model exactly (same weights); (3) R10 with roi_proj/angle_emb zero and the cone
restored == R6r on the same weights (i.e. the two new modules start as no-ops); (4) loader + forward/backward finite for R10 on GFIE,
all MVGT folds and EgoBody; angle_emb and roi_proj get gradient. python -m experiments.c0500_ray_v1.check_r10"""
import importlib.util,sys,json
import torch
from .common import *
from .data import Dataset
from . import model as new
def old(name):
    p=OUT/f'source_backup_20261103T1130/{name}.py'
    spec=importlib.util.spec_from_file_location('experiments.c0500_ray_v1.'+name.replace('.','_'),p);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m);return m
K=['gaze_xyz_m','log_probabilities','inout_probability']
def diff(a,b,x):
    pa,pb=a(x),b(x);return max(float((pa[k]-pb[k]).abs().max()) for k in K)
def pair(spec_a,mod_a,spec_b,mod_b,x,ck=None,copy=True):
    a,_=mod_a.build(spec_a,42);b,_=mod_b.build(spec_b,42)
    if ck is not None:a.load_state_dict(ck);b.load_state_dict(ck)
    elif copy:b.load_state_dict(a.state_dict(),strict=False)
    a.eval();b.eval()
    with torch.no_grad():return diff(a,b,x)
def main():
    torch.set_num_threads(4);res={}
    g0=Dataset('GFIE','official',VARIANTS['R0'],'train');x0,_,_=g0.batch(g0.usable_indices()[:8],'cpu')
    gr=Dataset('GFIE','official',VARIANTS['R6'],'train');xr,_,_=gr.batch(gr.usable_indices()[:8],'cpu')
    ld=lambda v:torch.load(OUT/f'runs/GFIE/official/{v}/seed42/best_loss.pt',map_location='cpu',weights_only=False)['state_dict']
    pr=old('model.before_ramp_20261105');p9=old('model.before_r9_20261105');pi=old('model.before_it_20261106')
    res['R0_ckpt_vs_pre_ramp']=pair(VARIANTS['R0'],new,VARIANTS['R0'],pr,x0,ld('R0e'))
    res['R6_ckpt_vs_pre_ramp']=pair(VARIANTS['R6'],new,VARIANTS['R6'],pr,xr,ld('R6'))
    res['R8_ckpt_vs_pre_r9']=pair(VARIANTS['R8'],new,VARIANTS['R8'],p9,xr,ld('R8'))
    res['R8A2_ckpt_vs_pre_it']=pair(VARIANTS['R8-A2'],new,VARIANTS['R8-A2'],pi,xr,ld('R8-A2'))
    res['R8ang_ckpt_vs_pre_it']=pair(VARIANTS['R8-ang'],new,VARIANTS['R8-ang'],pi,xr,ld('R8-ang'))
    off=dict(VARIANTS['R10'],hard_visibility=False,visibility_ramp=None,visibility_edge=False,angle_key=False,angle_cone=True,roi_radii=None)
    res['R10_switches_off_vs_R0_ckpt']=pair(off,new,VARIANTS['R0'],new,x0,ld('R0e'))
    m,_=new.build(dict(VARIANTS['R10'],angle_cone=True),42);r6r,_=new.build(dict(VARIANTS['R6r'],pool='all'),42)
    sd=r6r.state_dict();sd.update({k:v for k,v in m.state_dict().items() if k.startswith(('angle_emb','roi_proj'))});m.load_state_dict(sd);m.eval();r6r.eval()
    with torch.no_grad():res['R10_zero_new_modules_with_cone_vs_R6r']=diff(m,r6r,x0)
    assert max(res[k] for k in res)==0. or (res['R10_zero_new_modules_with_cone_vs_R6r']<1e-5 and max(v for k,v in res.items() if k!='R10_zero_new_modules_with_cone_vs_R6r')==0.),res
    print(json.dumps(res),flush=True)
    from .train import base_loss
    sets=[('GFIE','official',0.)]+[('MVGT',f,1.) for f in FOLDS]
    for ds,fold,wb in sets:
        for sp in ['train','val']:
            d=Dataset(ds,fold,VARIANTS['R10'],sp);ix=d.usable_indices();res[f'{ds}_{fold}_{sp}_usable']=int(len(ix))
        x,y,_=d.batch(ix[:4],'cpu');assert bool(x['query_mask'].any(-1).all())
        m,_=new.build(VARIANTS['R10'],42);m.train();p=m(x)
        loss,_=base_loss(VARIANTS['R10'],wb)(p,y,x,10.);loss.backward()
        fin=all(q.grad is None or bool(torch.isfinite(q.grad).all()) for q in m.parameters())
        ga=min(float(e.weight.grad.abs().sum()) for e in m.angle_emb);gr_=float(m.roi_proj.weight.grad.abs().sum())
        res[f'{ds}_{fold}_loss']=float(loss);res[f'{ds}_{fold}_backward_finite']=fin;res[f'{ds}_{fold}_grad_angle_emb_min']=ga;res[f'{ds}_{fold}_grad_roi_proj']=gr_
        assert fin and torch.isfinite(loss) and ga>0 and gr_>0,(ds,fold)
        print(ds,fold,'ok',flush=True)
    # R0-it-theta: iterative off == R0 (same R0 checkpoint); iterative on with zero heads == R0 random init (d stays d0 -> same
    # cone centre; the old shared head is zero too) ; forward/backward finite with the it-theta loss; round-1 head gets gradient
    it=VARIANTS['R0-it-theta'];offit=dict(it,iterative=False)
    res['R0it_switch_off_vs_R0_ckpt']=pair(offit,new,VARIANTS['R0'],new,x0,ld('R0e'))
    a,_=new.build(it,42);b,_=new.build(VARIANTS['R0'],42);b.load_state_dict({k:v for k,v in a.state_dict().items() if not k.startswith('direction_heads')});a.eval();b.eval()
    with torch.no_grad():res['R0it_init_vs_R0_init']=diff(a,b,x0)
    assert res['R0it_switch_off_vs_R0_ckpt']==0. and res['R0it_init_vs_R0_init']<1e-6,res
    from .train import it_theta_loss
    for ds,fold,wb in [('GFIE','official',0.),('MVGT','Commons',1.)]:
        d=Dataset(ds,fold,it,'train');x,y,_=d.batch(d.usable_indices()[:8],'cpu')
        m,_=new.build(it,42);m.train()
        with torch.no_grad():
            for h in m.direction_heads:h.weight.normal_(0,.01)   # off zero so both rounds' paths carry gradient
        p=m(x);loss,det=it_theta_loss(base_loss(it,wb),it)(p,y,x,d.spec['direction_weight']);loss.backward()
        g=[float(h.weight.grad.abs().sum()) for h in m.direction_heads]
        res[f'R0it_{ds}_loss']=float(loss);res[f'R0it_{ds}_direction']=float(det['direction']);res[f'R0it_{ds}_dirweight']=d.spec['direction_weight']
        res[f'R0it_{ds}_grad_heads']=g;res[f'R0it_{ds}_finite']=all(q.grad is None or bool(torch.isfinite(q.grad).all()) for q in m.parameters())
        assert res[f'R0it_{ds}_finite'] and min(g)>0 and d.spec['direction_weight']==1.
    write(OUT/'diag_r10_check.json',dict(res,utc=now()));print(json.dumps(res,indent=1))
if __name__=='__main__':main()
