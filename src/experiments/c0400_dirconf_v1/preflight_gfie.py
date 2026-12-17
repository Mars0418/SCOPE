"""CPU preflight (GFIE batch): DC == C0400 bitwise at init; finite loss/grads; new params receive gradient; loss decreases."""
import os,sys,json,torch,numpy as np
sys.path.insert(0,'/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project/src')
from experiments.c0400_dirconf_v1 import train_gfie as t
from cvgte.training import atomic_json
torch.set_num_threads(4);dev=os.environ.get('DEV','cpu')
tr=t.Dataset([x for x in t.g.ROWS if x['split']=='train'][:6]);x,y,ids=tr.batch(np.arange(6),dev)
rep={}
for seed in [42,43]:
    dc,_=t.build(seed);base,_,_=t.r.build_model('C0400',seed);dc=dc.to(dev);base=base.to(dev)
    sd=base.state_dict();assert all(torch.equal(sd[k],dc.state_dict()[k]) for k in sd)
    with torch.no_grad():
        p,q=dc(x),base(x)
        for k in ['probabilities','gaze_xyz_m','inout_probability','auxiliary_direction']:assert torch.equal(p[k],q[k]),k
    opt=torch.optim.Adam(dc.parameters(),1e-4);before=float(t.r.loss(dc(x),y,x,1.)[0]);gn={}
    for i in range(8):
        opt.zero_grad();v=t.r.loss(dc(x),y,x,1.)[0];v.backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in dc.parameters())
        if i==1:gn=dict(alpha=[float(b.width_alpha.grad) for b in dc.blocks],emb_last=float(dc.confidence_embedding[2].weight.grad.norm()))
        opt.step()
    with torch.no_grad():after=float(t.r.loss(dc(x),y,x,1.)[0])
    assert after<before and all(abs(a)>0 for a in gn['alpha']) and gn['emb_last']>0
    rep[seed]=dict(bitwise_equal_init=True,before=before,after=after,grad_step2=gn,conf=x['direction_confidence'].tolist())
print(json.dumps(rep,indent=1))
atomic_json(t.g.ROOT/'outputs/c0400_dirconf_v1/gfie/preflight_cpu.json',dict(status='passed',samples=ids,results=rep))
