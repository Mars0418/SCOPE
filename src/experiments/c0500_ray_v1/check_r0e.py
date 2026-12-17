"""2026-11-03 pre-launch check: current code reproduces the original GFIE R0 seed42 best_loss predictions; R0e == R0 init;
R0e_noapp forward/backward sane. Read-only w.r.t. runs."""
import json,numpy as np,torch
from cvgte.uniform_decode import decode_prediction
from experiments.c0500_ray_v1.common import *
from experiments.c0500_ray_v1.data import Dataset
from experiments.c0500_ray_v1.train import build,make_loss
torch.set_num_threads(8);run=OUT/'runs/GFIE/official/R0/seed42'
orig={json.loads(l)['sample_id']:json.loads(l) for l in open(run/'evaluation_best_loss/predictions_global_mean.jsonl')}
sd=torch.load(run/'best_loss.pt',map_location='cpu',weights_only=False)['state_dict']
res={}
m0,_=build(VARIANTS['R0'],42);me,_=build(VARIANTS['R0e'],42);mn,_=build(VARIANTS['R0e_noapp'],42)
res['init_identical_R0_R0e']=all(torch.equal(a,b) for a,b in zip(m0.state_dict().values(),me.state_dict().values()))
res['init_identical_R0_noapp']=all(torch.equal(a,b) for a,b in zip(m0.state_dict().values(),mn.state_dict().values()))
me.load_state_dict(sd);me.eval()
ds=Dataset('GFIE','official',VARIANTS['R0e'],'test',labels=False);idx=ds.usable_indices()[::21][:300];d=[]
with torch.inference_mode():
    for s in range(0,len(idx),8):
        x,_,_=ds.batch(idx[s:s+8],'cpu');g=decode_prediction(me(x),x,'global_mean')['gaze_xyz_m'].numpy()
        for j,i in enumerate(idx[s:s+8]):d.append(float(np.linalg.norm(g[j]-np.array(orig[ds.rows[i]['sample_id']]['gaze_xyz_cm']))))
res['test_subset']=len(d);res['max_pred_diff_cm']=max(d);res['mean_pred_diff_cm']=float(np.mean(d))
tr=Dataset('GFIE','official',VARIANTS['R0e_noapp'],'train');x,y,_=tr.batch(tr.usable_indices()[:8],'cpu');mn.train()
v,det=make_loss(0.)(mn(x),y,x,10.);v.backward()
g=lambda n:sum(float(p.grad.abs().sum()) for k,p in mn.named_parameters() if k.startswith(n) and p.grad is not None)
res['noapp_loss']=float(v);res['noapp_semantic_projection_grad']=g('semantic_projection');res['noapp_total_grad']=g('')
print(json.dumps(res,indent=1))
