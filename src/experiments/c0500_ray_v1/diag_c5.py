"""Read-only diagnosis of C5 / C5n (best_loss and best_3d checkpoints, test split): what the point distribution looks like and
where the error comes from. Per sample: entropy and effective support of p, top-1 prob, probability mass within 25 cm of the
target, whether argmax lands within 25 cm, distance of the global-mean output to the nearest candidate (off-surface),
nearest candidate to target (coverage), initial / final angle. Also FiLM magnitude (does the head token do anything).
python -m experiments.c0500_ray_v1.diag_c5"""
import json
import numpy as np,torch
from .common import *
from .data import Dataset,eval_target_eye
from .train import build,run_dir
class A:pass
def one(ds,fold,var,seed,sel):
    a=A();a.dataset,a.fold,a.variant,a.seed=ds,fold,var,seed;ck=run_dir(a)/f'{sel}.pt'
    if not ck.exists():return None
    spec=VARIANTS[var];m,_=build(spec,seed);m.load_state_dict(torch.load(ck,map_location='cpu',weights_only=False)['state_dict']);m.cuda().eval()
    te=Dataset(ds,fold,spec,'test',labels=False);act=te.usable_indices();R=[];film=[]
    if m.head_token:
        hook=m.film.register_forward_hook(lambda mod,i,o:film.append(o.detach().abs().mean().item()))
    with torch.inference_mode():
        for s in range(0,len(act),16):
            ix=act[s:s+16];x,_,_=te.batch(ix,'cuda');p=m(x)
            P=p['probabilities'];pts=x['query_xyz_m'];mask=x['query_mask']
            for j,i in enumerate(ix):
                T,E=eval_target_eye(ds,te.rows[i])
                if T is None or E is None:continue
                T=torch.tensor(T,device=P.device,dtype=torch.float32);pj=P[j][mask[j]];q=pts[j][mask[j]]
                d=torch.linalg.vector_norm(q-T,dim=-1);g=p['gaze_xyz_m'][j]
                ent=float(-(pj.clamp_min(1e-12)*pj.clamp_min(1e-12).log()).sum())
                am=int(pj.argmax())
                def ang(v):v=v/np.linalg.norm(v);w=(T.cpu().numpy()-E);w=w/np.linalg.norm(w);return float(np.degrees(np.arccos(np.clip(v@w,-1,1))))
                R.append(dict(err=float(torch.linalg.vector_norm(g-T)),entropy=ent,eff_support=float(np.exp(ent)),top1=float(pj.max()),
                    mass25=float(pj[d<=25].sum()),argmax_hit25=bool(d[am]<=25),argmax_err=float(d[am]),
                    out_to_surface=float(torch.linalg.vector_norm(q-g,dim=-1).min()),nearest_cand=float(d.min()),
                    init_angle=ang(x['direction_world'][j].cpu().numpy()),final_angle=ang(g.cpu().numpy()-E)))
    if m.head_token:hook.remove()
    return R,(float(np.mean(film)) if film else None)
def summ(R):
    k=lambda f:[r[f] for r in R];e=np.array(k('err'))
    big=e>100
    return dict(n=len(R),err_mean=float(e.mean()),err_median=float(np.median(e)),err_p90=float(np.percentile(e,90)),frac_gt1m=float(big.mean()),
        share_of_total_error_from_gt1m=float(e[big].sum()/e.sum()),
        eff_support=float(np.median(k('eff_support'))),top1=float(np.mean(k('top1'))),mass25=float(np.mean(k('mass25'))),
        argmax_hit25=float(np.mean(k('argmax_hit25'))),argmax_err=float(np.mean(k('argmax_err'))),
        out_to_surface_median=float(np.median(k('out_to_surface'))),out_off_surface_gt10=float(np.mean(np.array(k('out_to_surface'))>10)),
        nearest_cand=float(np.mean(k('nearest_cand'))),init_angle=float(np.mean(k('init_angle'))),final_angle=float(np.mean(k('final_angle'))),
        corr_err_initangle=float(np.corrcoef(e,k('init_angle'))[0,1]),
        err_when_init_lt10=float(e[np.array(k('init_angle'))<10].mean()),err_when_init_ge20=float(e[np.array(k('init_angle'))>=20].mean()) if (np.array(k('init_angle'))>=20).any() else None,
        frac_init_ge20=float((np.array(k('init_angle'))>=20).mean()))
def curves(ds,fold,var,seed):
    a=A();a.dataset,a.fold,a.variant,a.seed=ds,fold,var,seed;h=load(run_dir(a)/'history.json')
    b3=min(h,key=lambda r:r['val']['distance_3d_cm']);bl=min(h,key=lambda r:r['val']['loss'])
    return dict(epochs=len(h),best3_epoch=b3['epoch'],bestloss_epoch=bl['epoch'],val3d_first=h[0]['val']['distance_3d_cm'],val3d_best=b3['val']['distance_3d_cm'],
        val3d_last=h[-1]['val']['distance_3d_cm'],train_kl_first=h[0]['train']['kl'],train_kl_last=h[-1]['train']['kl'],val_kl_best=min(r['val']['kl'] for r in h),
        val_kl_last=h[-1]['val']['kl'],train_dir_last=h[-1]['train']['direction'],val_dir_last=h[-1]['val']['direction'])
def main():
    out={}
    for var in ['C5','C5n']:
        for sel in ['best_loss','best_3d']:
            allR=[];film=[];per={}
            for f in ['Commons','Kitchen','Lab','Shop']:
                for s in [42,43]:
                    r=one('MVGT',f,var,s,sel)
                    if r:allR+=r[0];per[f'{f}/s{s}']=summ(r[0]);film.append(r[1])
            out[f'MVGT/{var}/{sel}']=dict(all=summ(allR),per=per,film_abs_mean=film)
            r=one('GFIE','official',var,42,sel)
            if r:out[f'GFIE/{var}/{sel}']=dict(all=summ(r[0]),film_abs_mean=r[1])
            print(var,sel,json.dumps(out[f'MVGT/{var}/{sel}']['all']),flush=True)
        out[f'curves/{var}']={f'MVGT/{f}/s{s}':curves('MVGT',f,var,s) for f in ['Commons','Kitchen','Lab','Shop'] for s in [42,43]}
        out[f'curves/{var}']['GFIE/s42']=curves('GFIE','official',var,42)
    write(OUT/'diag_c5.json',out)
if __name__=='__main__':main()
