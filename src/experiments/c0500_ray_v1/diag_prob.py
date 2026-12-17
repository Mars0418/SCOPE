"""2026-11-03 inference-only: are output probabilities flat (global_mean ~ candidate prior)? GFIE test, one run dir + selection.
Per frame: max p, exp(entropy), top-1/5/20 mass, share of valid candidates with p in [.01,.1) and <.01, mass within 10/25 cm of GT,
argmax hit<=25 cm, argmax/global-mean angle & 3D; no-model baselines over the same valid candidates: (a) uniform mean,
(b) prior-weighted mean w=exp(-theta^2/2s^2) wrt d0 (s = the pool's sampling sigma: WSE 15 deg, ray = fitted sigma),
(c) d0 (angle; 3D = candidate with the smallest angle to d0). Angle between global-mean and uniform-mean directions.
python -m experiments.c0500_ray_v1.diag_prob DATASET VARIANT SEED SELECTION"""
import sys,json,numpy as np,torch
from experiments.c0500_ray_v1.common import *
from experiments.c0500_ray_v1.data import Dataset,eval_target_eye
from experiments.c0500_ray_v1.train import build
def ang(a,b):
    a=np.asarray(a,float);b=np.asarray(b,float);return np.degrees(np.arccos(np.clip((a*b).sum(-1)/np.linalg.norm(a,axis=-1)/np.linalg.norm(b,axis=-1),-1,1)))
def main(ds_,var,seed,sel):
    torch.set_num_threads(8);spec=VARIANTS[var];run=OUT/f'runs/{ds_}/official/{var}/seed{seed}'
    m,_=build(spec,seed);m.load_state_dict(torch.load(run/f'{sel}.pt',map_location='cpu',weights_only=False)['state_dict']);m.eval()
    sig=load(OUT/f'inputs/{ds_}/ray_sigma.json')['sigma_deg'] if spec['pool']=='ray' else 15.
    te=Dataset(ds_,'official',spec,'test',labels=False);idx=te.usable_indices();vis=set(f['sample_id'] for f in load(OUT/'vis_batch2/frames.json')['frames']);R=[];top={}
    with torch.inference_mode():
        for s in range(0,len(idx),16):
            ix=idx[s:s+16];x,_,_=te.batch(ix,'cpu');p=m(x)
            P=p['probabilities'].numpy();G=p['gaze_xyz_m'].numpy();Q=x['query_xyz_m'].numpy();D=x['direction_world'].numpy();V=p['valid'].numpy().any(1)
            for j,i in enumerate(ix):
                row=te.rows[i];T,E=eval_target_eye(ds_,row);v=V[j];pr=P[j][v];pt=Q[j][v];pr=pr/pr.sum();o=np.sort(pr)[::-1]
                th=ang(pt-E,D[j][None]);w=np.exp(-th**2/(2*sig**2));w/=w.sum();dist=np.linalg.norm(pt-T,axis=1);am=pt[pr.argmax()]
                ua=pt.mean(0);pw=(w[:,None]*pt).sum(0);d0p=pt[th.argmin()];H=-(pr*np.log(np.clip(pr,1e-30,1))).sum()
                r=dict(n=int(v.sum()),pmax=float(o[0]),eff=float(np.exp(H)),top1=float(o[0]),top5=float(o[:5].sum()),top20=float(o[:20].sum()),
                    share_mid=float(((pr>=.01)&(pr<.1)).mean()),share_low=float((pr<.01).mean()),mass10=float(pr[dist<=10].sum()),mass25=float(pr[dist<=25].sum()),
                    am_hit25=float(np.linalg.norm(am-T)<=25),am_ang=float(ang(am-E,T-E)),am_3d=float(np.linalg.norm(am-T)),
                    gm_ang=float(ang(G[j]-E,T-E)),gm_3d=float(np.linalg.norm(G[j]-T)),uni_ang=float(ang(ua-E,T-E)),uni_3d=float(np.linalg.norm(ua-T)),
                    pri_ang=float(ang(pw-E,T-E)),pri_3d=float(np.linalg.norm(pw-T)),d0_ang=float(ang(D[j],T-E)),d0_3d=float(np.linalg.norm(d0p-T)),gm_vs_uni=float(ang(G[j]-E,ua-E)))
                R.append(r)
                if row['sample_id'] in vis:top[row['sample_id']]=dict(top5=[round(float(q),4) for q in o[:5]],eff=round(r['eff'],1),n=r['n'])
    k=R[0].keys();S={q:dict(mean=float(np.mean([r[q] for r in R])),median=float(np.median([r[q] for r in R]))) for q in k}
    g=lambda a:(S['d0_ang']['mean']-S[a]['mean'])/(S['d0_ang']['mean']-S['gm_ang']['mean'])
    out=dict(dataset=ds_,variant=var,seed=seed,selection=sel,frames=len(R),sigma_prior_deg=sig,summary=S,gain_share_uniform=g('uni_ang'),gain_share_prior=g('pri_ang'),vis_top=top,utc=now())
    write(OUT/f'diag_prob/{ds_}_{var}_s{seed}_{sel}.json',out);print(json.dumps(out,indent=1)[:3000])
if __name__=='__main__':a=sys.argv[1:];main(a[0],a[1],int(a[2]),a[3])
