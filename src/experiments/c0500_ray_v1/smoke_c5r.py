"""Smoke test for C5r (no checkpoints written to runs/): (1) C5 with aug=None reproduces the saved GFIE C5 checkpoint's outputs;
(2) C5 and C5r each trained STEPS steps on GFIE train from the same seed, then train/val 3D error, final angle, KL on fixed subsets.
python -m experiments.c0500_ray_v1.smoke_c5r --steps 3000"""
import argparse,json,time
import numpy as np,torch
from torch.nn import functional as F
from experiments.c0400_lossweight_v1.common import make_loss
from .common import *
from .data import Dataset
from .train import build
@torch.no_grad()
def evaluate(m,ds,idx):
    m.eval();loss=make_loss(0.);d3=[];ang=[];kl=[]
    for s in range(0,len(idx),16):
        x,y,_=ds.batch(idx[s:s+16],'cuda');p=m(x);v,det=loss(p,y,x,10.);kl.append(float(det['kl']))
        g=y['target_valid'].bool();d3+=torch.linalg.vector_norm(p['gaze_xyz_m']-y['target_xyz'],dim=-1)[g].tolist()
        a=F.normalize(p['gaze_xyz_m']-x['eye_xyz'],dim=-1);b=F.normalize(y['target_xyz']-x['eye_xyz'],dim=-1)
        ang+=torch.rad2deg(torch.acos((a*b).sum(-1).clamp(-1,1)))[g].tolist()
    return dict(d3=float(np.mean(d3)),angle=float(np.mean(ang)),kl=float(np.mean(kl)))
def main(a):
    res={}
    # (1) unchanged behaviour of C5 when no augmentation is configured
    spec=VARIANTS['C5'];m,_=build(spec,42);ck=OUT/'runs/GFIE/official/C5/seed42/best_loss.pt'
    m.load_state_dict(torch.load(ck,map_location='cpu',weights_only=False)['state_dict']);m.cuda()
    va=Dataset('GFIE','official',spec,'val');vi=va.usable_indices()[::12][:500];res['c5_checkpoint_val']=evaluate(m,va,vi)
    tr0=Dataset('GFIE','official',spec,'train');ti=np.random.default_rng(0).permutation(tr0.usable_indices())
    for var in ['C5','C5r']:
        spec=VARIANTS[var];m,_=build(spec,42);m.cuda()
        opt=torch.optim.AdamW(m.parameters(),lr=1e-4,weight_decay=spec['weight_decay']) if spec.get('weight_decay') else torch.optim.Adam(m.parameters(),lr=1e-4)
        tr=Dataset('GFIE','official',spec,'train');loss=make_loss(0.);t0=time.time()
        for st in range(a.steps):
            idx=ti[(st*8)%len(ti):(st*8)%len(ti)+8];m.train();x,y,_=tr.batch(idx,'cuda')
            n0=int(x['query_mask'].sum());p=m(x);v,_=loss(p,y,x,10.);opt.zero_grad();v.backward();opt.step()
            if st==0:res[var+'_first_step']=dict(loss=float(v),mask_before=n0,mask_after=int(x['query_mask'].sum()))
        res[var]=dict(seconds=time.time()-t0,train=evaluate(m,tr,ti[:500]),val=evaluate(m,va,vi))
        print(var,json.dumps(res[var]),flush=True)
    write(OUT/'smoke_c5r.json',res);print(json.dumps(res,indent=1))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--steps',type=int,default=3000);main(ap.parse_args())
