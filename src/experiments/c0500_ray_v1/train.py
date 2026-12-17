"""Training/evaluation for C0500 2x2. Same loss, Adam 1e-4, batch 8, two checkpoints (val global-mean 3D, val loss),
early stop when both stalled >=10 epochs, max 100 (MVGT) / 60 (GFIE) epochs as C0400.
python -m experiments.c0500_ray_v1.train --dataset MVGT --fold Lab --variant R3 --seed 42"""
import argparse,fcntl,time,random,traceback,os,hashlib
import numpy as np,torch
from cvgte.training import seed_everything
from cvgte.uniform_decode import decode_prediction
from experiments.c0400_lossweight_v1.common import make_loss,make_run_epoch
from .common import *
from .data import Dataset,eval_target_eye
from . import model as _m,model_c5 as _c5,model_c6 as _c6
def build(spec,seed):return {'c5':_c5,'c6':_c6}.get(spec.get('model'),_m).build(spec,seed)
METHODS=['global_mean','argmax','local_mean']

def theta_loss(base,on):
    """Direction term as the angle in radians between (output point - eye) and (target - eye); its gradient does not shrink
    with the angle. run_epoch recomputes the reported loss as 10*KL + w_bce*BCE + lambda*detail['direction'], so the theta
    value is put into detail['direction'] to keep that total consistent."""
    if not on:return base
    from experiments.gaze_mixed400_best3d_v1 import run as r
    from torch.nn import functional as F
    def loss(p,y,x,dw):
        v,det=base(p,y,x,0.);q,good=r.targets(y,x)
        gt=F.normalize(y['target_xyz']-x['eye_xyz'],dim=-1,eps=1e-8)
        th=torch.acos(((p['auxiliary_direction']*gt).sum(-1)).clamp(-1+1e-6,1-1e-6))
        t=th[good].mean() if good.any() else v*0.
        det['direction']=t.detach();return v+dw*t,det
    return loss
def it_theta_loss(base,spec):
    """R0-it-theta: direction term = lambda2*theta(d2,gt) + lambda1*theta(d1,gt), theta=atan2(|a x b|, a.b) in radians (stable near 0
    and pi). KL/BCE from base unchanged. direction_weight is 1 for these variants, so run_epoch's reported loss
    10*KL + w_bce*BCE + 1*detail['direction'] equals the trained objective."""
    if not spec.get('it_theta'):return base
    from experiments.gaze_mixed400_best3d_v1 import run as r
    from torch.nn import functional as F
    l1,l2=spec['theta_weight_round1'],spec['theta_weight_round2']
    def th(a,g):return torch.atan2(torch.linalg.vector_norm(torch.cross(a,g,dim=-1),dim=-1),(a*g).sum(-1))
    def loss(p,y,x,dw):
        v,det=base(p,y,x,0.);q,good=r.targets(y,x)
        gt=F.normalize(y['target_xyz']-x['eye_xyz'],dim=-1,eps=1e-8)
        t=(l2*th(p['auxiliary_direction'],gt)+l1*th(p['ray_round1'],gt))[good].mean() if good.any() else v*0.
        det['direction']=t.detach();return v+dw*t,det
    return loss
def c6_loss(wb):
    """C0600: 10*KL(q_region || P) + wb*BCE + dw*theta_2 (radians, round-2 ray only). q_region = sum_i A_ik q_i with the
    assignment A detached, so the grouping cannot move the target. detail['direction'] holds theta_2 so run_epoch's
    recomputed validation loss equals the training objective."""
    from experiments.gaze_mixed400_best3d_v1 import run as r
    from torch.nn import functional as F
    def loss(p,y,x,dw):
        q,good=r.targets(y,x);qk=torch.einsum('bn,bnk->bk',q,p['assignment'].detach());qk=qk/qk.sum(-1,keepdim=True).clamp_min(1e-30)
        zero=p['region_log_prob'].sum()*0.
        kl=((qk*(qk.clamp_min(1e-30).log()-p['region_log_prob'])).sum(-1))[good].mean() if good.any() else zero
        gt=F.normalize(y['target_xyz']-x['eye_xyz'],dim=-1,eps=1e-8)
        th=torch.acos((p['auxiliary_direction']*gt).sum(-1).clamp(-1+1e-6,1-1e-6));t=th[good].mean() if good.any() else zero
        mask=y['inout_valid'].bool()
        bce=F.binary_cross_entropy(p['inout_probability'][mask].clamp(1e-6,1-1e-6),y['inout'][mask].float()) if mask.any() else zero
        v=10*kl+wb*bce+dw*t
        return v,dict(kl=kl.detach(),direction=t.detach(),inout_bce=bce.detach(),spatial_samples=int(good.sum()),inout_views=int(mask.sum()),
            supervised_samples=int((good|mask.any(-1)).sum()))
    return loss
@torch.no_grad()
def c6_val_diag(model,va,idx):
    """Per-validation C0600 health check on a fixed 200-sample subset: effective number of regions, largest region share,
    top-region probability, spatial radius of the top region (cm), ray angle initial/round1/round2 (deg)."""
    from torch.nn import functional as F
    model.eval();acc={k:[] for k in ['effective_regions','largest_region_share','top_region_prob','top_region_radius_cm','ray_initial_deg','ray_round1_deg','ray_round2_deg']}
    for s in range(0,len(idx),8):
        x,y,_=va.batch(idx[s:s+8],'cuda');p=model(x);A=p['assignment'];sz=A.sum(1)/A.sum((1,2))[:,None].clamp_min(1e-12)
        acc['effective_regions']+=torch.exp(-(sz.clamp_min(1e-12)*sz.clamp_min(1e-12).log()).sum(-1)).tolist()
        acc['largest_region_share']+=sz.max(-1).values.tolist();acc['top_region_prob']+=p['region_prob'].max(-1).values.tolist()
        k=p['region_prob'].argmax(-1);w=A.gather(2,k[:,None,None].expand(-1,A.shape[1],1)).squeeze(-1)
        d=torch.linalg.vector_norm(x['query_xyz_m']-p['gaze_xyz_m'][:,None],dim=-1)
        acc['top_region_radius_cm']+=((w*d).sum(-1)/w.sum(-1).clamp_min(1e-6)).tolist()
        good=y['target_valid'].bool();gt=F.normalize(y['target_xyz']-x['eye_xyz'],dim=-1)
        for key,v in [('ray_initial_deg',x['direction_world'].float()),('ray_round1_deg',p['ray_round1']),('ray_round2_deg',p['auxiliary_direction'])]:
            acc[key]+=torch.rad2deg(torch.acos((F.normalize(v,dim=-1)*gt).sum(-1).clamp(-1,1)))[good].tolist()
    return {k:float(np.mean(v)) if v else None for k,v in acc.items()}
def region_loss(base,w):
    """Adds w * CE on the region holding the supported candidate nearest to the target (C0500). Validation 'loss' used for
    best_loss selection is recomputed by run_epoch from KL/direction only, so the region term does not enter selection."""
    if not w:return base
    from experiments.gaze_mixed400_best3d_v1 import run as r
    def loss(p,y,x,dw):
        v,det=base(p,y,x,dw);q,good=r.targets(y,x);sup=p['valid'].any(1)
        star=(q*sup).argmax(-1);rs=p['region_id'].gather(1,star[:,None]).squeeze(1);ok=good&(rs>=0)
        ce=-(p['region_log_prob'].gather(1,rs.clamp_min(0)[:,None]).squeeze(1))[ok].mean() if ok.any() else v*0.
        det['region_ce']=ce.detach();return v+w*ce,det
    return loss
def angle_targets(y,x,st_deg,sr_frac):
    """Angle-oriented KL target: q_i ~ exp(-theta_i^2/(2 st^2) - dr_i^2/(2 (sr*S)^2)) over supported candidates; theta_i = angle
    between (x_i-E) and (T-E), dr_i = |x_i-E|-|T-E|, S = scene scale. Same validity mask and nearest-energy shift as r.targets."""
    pts=x['query_xyz_m'];mask=x['query_mask'].bool()&torch.isfinite(pts).all(-1);T=y['target_xyz']
    good=y['common_localization'].bool()&y['target_valid'].bool()&torch.isfinite(T).all(-1)&mask.any(-1)
    E=x['eye_xyz'].double();T=torch.where(good[:,None],T.double(),E+1)
    v=pts.double()-E[:,None];g=T-E;rv=torch.linalg.vector_norm(v,dim=-1).clamp_min(1e-9);rg=torch.linalg.vector_norm(g,dim=-1).clamp_min(1e-9)
    th=torch.acos(((v*g[:,None]).sum(-1)/(rv*rg[:,None])).clamp(-1,1));st=float(np.deg2rad(st_deg));sr=sr_frac*x['scene_scale_m'].double()[:,None]
    energy=(th**2/(2*st**2)+(rv-rg[:,None])**2/(2*sr**2)).masked_fill(~mask,torch.inf)
    mn=energy.amin(-1,keepdim=True);mn=torch.where(torch.isfinite(mn),mn,torch.zeros_like(mn))
    q=torch.softmax((-(energy-mn)).masked_fill(~mask,-1e30),-1)*mask*good[:,None];q=q/q.sum(-1,keepdim=True).clamp_min(1e-30)
    return q.to(pts.dtype),good
def make_angle_loss(wb,spec):
    """make_loss (c0400) with the KL target replaced by angle_targets; BCE and the (1-cos) slot unchanged (theta_loss swaps it)."""
    from torch.nn import functional as F
    st,sr=spec['sigma_theta_deg'],spec['sigma_r_fraction']
    def loss(p,y,x,dw):
        q,good=angle_targets(y,x,st,sr);zero=p['log_probabilities'].sum()*0.
        kl=(q*(q.clamp_min(1e-30).log()-p['log_probabilities'])).sum(-1)[good].mean() if good.any() else zero
        gt=F.normalize(y['target_xyz']-x['eye_xyz'],dim=-1,eps=1e-8)
        direction=(1-(p['auxiliary_direction']*gt).sum(-1).clamp(-1,1))[good].mean() if good.any() else zero
        mask=y['inout_valid'].bool()
        bce=F.binary_cross_entropy(p['inout_probability'][mask].clamp(1e-6,1-1e-6),y['inout'][mask].float()) if mask.any() else zero
        return 10*kl+wb*bce+dw*direction,dict(kl=kl.detach(),direction=direction.detach(),inout_bce=bce.detach(),spatial_samples=int(good.sum()),
            inout_views=int(mask.sum()),supervised_samples=int((good|mask.any(-1)).sum()))
    return loss
def base_loss(spec,wb):return make_angle_loss(wb,spec) if spec.get('kl_target')=='angle' else make_loss(wb)
def run_dir(a):return OUT/'runs'/a.dataset/a.fold/a.variant/f'seed{a.seed}'
def save(p,obj):
    p=Path(p);t=p.with_suffix(p.suffix+'.tmp');torch.save(obj,t);t.replace(p)
def angle(a,b):
    a=np.asarray(a,float);b=np.asarray(b,float);n=np.linalg.norm(a)*np.linalg.norm(b)
    return None if n<1e-12 else float(np.degrees(np.arccos(np.clip(a@b/n,-1,1))))
def stat(rs,k):
    v=[r[k] for r in rs if r.get(k) is not None]
    return dict(n=len(v),mean=float(np.mean(v)) if v else None,median=float(np.median(v)) if v else None)

def evaluate(a,spec,selection):
    out=run_dir(a);c=torch.load(out/(selection+'.pt'),map_location='cpu',weights_only=False)
    model,_=build(spec,a.seed);model.load_state_dict(c['state_dict']);model.cuda().eval()
    test=Dataset(a.dataset,a.fold,spec,'test',labels=False);act=test.usable_indices();aset=set(act.tolist())
    c6=spec.get('model')=='c6';methods=['top_region_centroid','region_mean'] if c6 else METHODS
    recs={m:[] for m in methods}
    with torch.inference_mode():
        for s in range(0,len(act),8):
            ix=act[s:s+8];x,_,ids=test.batch(ix,'cuda');p=model(x)
            dec={'top_region_centroid':dict(gaze_xyz_m=p['gaze_xyz_m']),'region_mean':dict(gaze_xyz_m=p['region_mean_xyz'])} if c6 else {m:decode_prediction(p,x,m) for m in METHODS}
            for j,i in enumerate(ix):
                row=test.rows[i];target,eye=eval_target_eye(a.dataset,row)
                d=x['direction_world'][j].cpu().numpy();pts=x['query_xyz_m'][j].cpu().numpy()[x['query_mask'][j].cpu().numpy()]
                ok=target is not None and eye is not None
                common=dict(sample_id=row['sample_id'],status='predicted',initial_angle_deg=angle(d,target-eye) if ok else None,
                    nearest_candidate_to_target_cm=float(np.linalg.norm(pts-target,axis=1).min()) if target is not None else None)
                if c6 and ok:
                    common.update(ray_round1_angle_deg=angle(p['ray_round1'][j].cpu().numpy(),target-eye),ray_round2_angle_deg=angle(p['auxiliary_direction'][j].cpu().numpy(),target-eye),
                        top_region_contains_target_25cm=bool((np.linalg.norm(pts-target,axis=1)[p['assignment'][j][x['query_mask'][j]].argmax(-1).cpu().numpy()==int(p['region_prob'][j].argmax())]<=25).any()) if True else None)
                for m,z in dec.items():
                    xyz=z['gaze_xyz_m'][j].cpu().numpy()
                    recs[m].append(dict(common,gaze_xyz_cm=xyz.tolist(),distance_3d_cm=float(np.linalg.norm(xyz-target)) if target is not None else None,
                        angle_deg=angle(xyz-eye,target-eye) if ok else None,distance_to_nearest_candidate_cm=float(np.linalg.norm(pts-xyz,axis=1).min())))
    fails=[dict(sample_id=r['sample_id'],status='abstained',reason=test.reason(r['sample_id'])) for i,r in enumerate(test.rows) if i not in aset]
    res=dict(checkpoint=str(out/(selection+'.pt')),epoch=c['epoch'],test_samples=len(test.rows),predicted=len(act),abstentions=len(fails),
        abstention_reasons={k:sum(f['reason']==k for f in fails) for k in {f['reason'] for f in fails}},methods={})
    d=out/('evaluation_'+selection);d.mkdir(exist_ok=True)
    for m,rs in recs.items():
        p=d/f'predictions_{m}.jsonl';p.write_text(''.join(json.dumps(r)+'\n' for r in rs+fails))
        res['methods'][m]=dict(distance_3d=stat(rs,'distance_3d_cm'),angle=stat(rs,'angle_deg'),initial_angle=stat(rs,'initial_angle_deg'),
            nearest_candidate_to_target_cm=stat(rs,'nearest_candidate_to_target_cm'),distance_to_nearest_candidate_cm=stat(rs,'distance_to_nearest_candidate_cm'),
            **({k:stat(rs,k) for k in ['ray_round1_angle_deg','ray_round2_angle_deg']} if c6 else {}),
            **({'top_region_hit25':float(np.mean([r['top_region_contains_target_25cm'] for r in rs if 'top_region_contains_target_25cm' in r]))} if c6 else {}),predictions=str(p))
    write(d/'metrics.json',res);return res

def main(a):
    spec=VARIANTS[a.variant];out=run_dir(a);out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(4)
    with (out/'task.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (out/'result.json').exists():print('ALREADY_COMPLETE');return
        tr,va=[Dataset(a.dataset,a.fold,spec,s) for s in ['train','val']];ti,vi=tr.usable_indices(),va.usable_indices()
        wb=spec.get('w_bce',1. if a.dataset in ('MVGT','MVGTi','EgoBody') else 0.);loss=c6_loss(wb) if spec.get('model')=='c6' else region_loss(it_theta_loss(theta_loss(base_loss(spec,wb),spec.get('dir_form')=='theta'),spec),spec.get('region_weight',0.));run_epoch=make_run_epoch(loss,wb)   # w_bce default 1 for MVGT and EgoBody (multi-view in/out labels), 0 for GFIE
        model,args=build(spec,a.seed);seed_everything(a.seed);model=model.cuda();opt=(torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=spec['weight_decay']) if spec.get('weight_decay') else torch.optim.Adam(model.parameters(),lr=1e-4))
        # 2026-11-03 (Mars): all new runs validate once per FULL epoch again (R0 schedule: max 60 GFIE / 100 MVGT epochs, patience 10).
        # The 16k-sample rounds (used by R0-ft/R0a/R2/C5ft, 11-01..11-03) are kept only for variants with schedule='chunk'.
        chunk=16000 if a.dataset not in ("MVGT","MVGTi") and spec.get("schedule")=="chunk" else None
        per=int(np.ceil(len(ti)/chunk)) if chunk else 1
        maxep=100 if a.dataset in ('MVGT','MVGTi') else 60*per
        config=dict(dataset=a.dataset,fold=a.fold,variant=a.variant,seed=a.seed,spec=spec,model=args,visibility=VISIBILITY,budget=BUDGET,
            eye=('E_input (RetinaFace mid-eye / head-box (.5,.4) fallback, triangulated) for input, candidates, loss and evaluation' if a.dataset=='MVGTi' else 'dataset eye for input, candidates, loss and evaluation (MVGT E_ref; GFIE annotation; EgoBody HoloLens device head position)'),
            train_usable=len(ti),train_rows=len(tr.rows),val_usable=len(vi),val_rows=len(va.rows),
            loss=(f"10*KL + {wb:g}*BCE + {spec['theta_weight_round2']:g}*theta(d2) + {spec['theta_weight_round1']:g}*theta(d1) (atan2, rad; cumulative residual, d1 detached as round-2 cone centre)" if spec.get('it_theta') else None) or f"10*KL + {wb:g}*BCE + {spec.get('direction_weight',10.):g}*({'theta_rad' if spec.get('dir_form')=='theta' else '1-cos'} of output/aux direction) + {spec.get('region_weight',0.):g}*regionCE"+(f" ; KL target angle-oriented sigma_theta={spec['sigma_theta_deg']:g}deg sigma_r={spec['sigma_r_fraction']:g}*S" if spec.get('kl_target')=='angle' else " ; KL target isotropic 3D sigma .05*S"),optimizer=('AdamW lr1e-4 wd%g batch8'%spec['weight_decay'] if spec.get('weight_decay') else 'Adam lr1e-4 batch8'),regularisation=dict(dropout=spec.get('dropout',0.),aug=spec.get('aug')),max_rounds=maxep,patience=10,validation_interval_samples=chunk or 'epoch',rounds_per_epoch=per,source_sha256={
            p.name:sha(p) for p in sorted((ROOT/'src/experiments/c0500_ray_v1').glob('*.py'))},slurm_job=os.environ.get('SLURM_JOB_ID'))
        write(out/'config.json',config)
        hist=[];best3=bestl=float('inf');bestl_ep=0;bad=0;first=1;prev=0.;last=out/'last.pt'
        if last.exists():
            c=torch.load(last,map_location='cpu',weights_only=False);model.load_state_dict(c['state_dict']);opt.load_state_dict(c['optimizer'])
            first=c['epoch']+1;hist=c['history'];best3=c['best3'];bestl=c['bestl'];bestl_ep=c['bestl_ep'];bad=c['bad'];prev=c['elapsed']
            torch.set_rng_state(c['rng_cpu']);torch.cuda.set_rng_state_all(c['rng_cuda']);np.random.set_state(c['rng_np']);random.setstate(c['rng_py'])
        start=time.time()
        for ep in range(first,maxep+1):
            if bad>=10 and ep-1-bestl_ep>=10:break
            e,k=(ep-1)//per+1,(ep-1)%per
            full=np.random.default_rng(a.seed+e).permutation(len(tr.rows));order=full[np.isin(full,ti)]
            if chunk:order=order[k*chunk:(k+1)*chunk]
            t0=time.time();training=run_epoch(model,tr,order,opt);t1=time.time()
            with torch.no_grad():validation=run_epoch(model,va,vi)
            if spec.get('model')=='c6':validation['c6_diag']=c6_val_diag(model,va,vi[:200])
            el=prev+time.time()-start;row=dict(epoch=ep,train=training,val=validation,train_seconds=t1-t0,seconds=el);hist.append(row)
            info=dict(state_dict=model.state_dict(),epoch=ep,seed=a.seed,variant=a.variant)
            if validation['distance_3d_cm']<best3:best3=validation['distance_3d_cm'];bad=0;save(out/'best_3d.pt',info)
            else:bad+=1
            if validation['loss']<bestl:bestl=validation['loss'];bestl_ep=ep;save(out/'best_loss.pt',info)
            save(last,dict(info,optimizer=opt.state_dict(),history=hist,best3=best3,bestl=bestl,bestl_ep=bestl_ep,bad=bad,elapsed=el,
                rng_cpu=torch.get_rng_state(),rng_cuda=torch.cuda.get_rng_state_all(),rng_np=np.random.get_state(),rng_py=random.getstate()))
            write(out/'history.json',hist);print('EPOCH',a.dataset,a.fold,a.variant,ep,round(validation['distance_3d_cm'],2),round(validation['loss'],4),round(t1-t0),json.dumps(validation.get('c6_diag')),flush=True)
        del model,opt;torch.cuda.empty_cache()
        sel={s:evaluate(a,spec,s) for s in ['best_3d','best_loss']}
        write(out/'result.json',dict(status='complete',config=config,selections=sel,epochs=hist[-1]['epoch'],train_seconds=prev+time.time()-start,utc=now()))
        print('COMPLETE',a.dataset,a.fold,a.variant,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',choices=["MVGT","MVGTi","GFIE","GFIEft","EgoBody"],required=True);p.add_argument('--fold',required=True)
    p.add_argument('--variant',choices=list(VARIANTS),required=True);p.add_argument('--seed',type=int,default=42);a=p.parse_args()
    try:main(a)
    except BaseException as e:
        write(run_dir(a)/'failure.json',dict(error=repr(e),traceback=traceback.format_exc(),utc=now(),job=os.environ.get('SLURM_JOB_ID')));raise
