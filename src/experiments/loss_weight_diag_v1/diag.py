"""LW_diag: read-only per-term loss magnitude / gradient diagnostic for C0400 (no training, no writes to run dirs)."""
import os,sys,json,time
SRC='/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project/src';sys.path.insert(0,SRC)
import numpy as np,torch
from torch.nn import functional as F
from pathlib import Path
from cvgte.training import seed_everything
O=Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project/outputs');OUTD=O/'loss_weight_diag_v1';OUTD.mkdir(exist_ok=True)
N=int(os.environ.get('NSAMP',800));SEED=42;BS=8
W=dict(kl=10.,bce=1.,dir=1.)
GROUPS=['direction_head','inout_head','point_head','backbone']
def group(name):
    for g in GROUPS[:3]:
        if name.startswith(g):return g
    return 'backbone'

def terms(p,y,x,targets):
    q,good=targets(y,x)
    each=(q*(q.clamp_min(1e-30).log()-p['log_probabilities'])).sum(-1)
    zero=p['log_probabilities'].sum()*0.
    kl=each[good].mean() if good.any() else zero
    gt=F.normalize(y['target_xyz']-x['eye_xyz'],dim=-1,eps=1e-8)
    d=1-(p['auxiliary_direction']*gt).sum(-1).clamp(-1,1)
    dr=d[good].mean() if good.any() else zero
    m=y['inout_valid'].bool()
    bce=F.binary_cross_entropy(p['inout_probability'][m].clamp(1e-6,1-1e-6),y['inout'][m].float()) if m.any() else zero
    # also angle of predicted 3D point direction (diagnostic, not in loss)
    pd=F.normalize(p['gaze_xyz_m']-x['eye_xyz'],dim=-1,eps=1e-8)
    ang_pt=torch.rad2deg(torch.arccos((pd*gt).sum(-1).clamp(-1,1)))[good]
    ang_aux=torch.rad2deg(torch.arccos((p['auxiliary_direction']*gt).sum(-1).clamp(-1,1)))[good]
    return dict(kl=kl,bce=bce,dir=dr),dict(good=int(good.sum()),iov=int(m.sum()),pos=float(y['inout'][m].sum()) if m.any() else 0.,
        ang_pt=ang_pt.detach().cpu().tolist(),ang_aux=ang_aux.detach().cpu().tolist())

def flat(gs,params,names):
    out={g:[] for g in GROUPS};out['all']=[]
    for (n,pp),gr in zip(zip(names,params),gs):
        v=(gr if gr is not None else torch.zeros_like(pp)).reshape(-1)
        out[group(n)].append(v);out['all'].append(v)
    return {k:torch.cat(v) if v else torch.zeros(0,device=params[0].device) for k,v in out.items()}

def cos(a,b):
    na,nb=a.norm(),b.norm()
    return float((a*b).sum()/(na*nb)) if na>0 and nb>0 else None

def diag(name,model,data,indices,targets,ref_loss):
    model=model.cuda().train();names,params=zip(*[(n,p) for n,p in model.named_parameters() if p.requires_grad])
    acc={t:{g:None for g in GROUPS+['all']} for t in W}
    raw={t:[] for t in W};wts={t:[] for t in W};norms={t:{g:[] for g in GROUPS+['all']} for t in W};coss={}
    cnt=dict(samples=0,good=0,iov=0,pos=0.);angp=[];anga=[];t0=time.time()
    for s in range(0,len(indices),BS):
        idx=indices[s:s+BS];x,y,_=data.batch(idx,'cuda');p=model(x)
        T,info=terms(p,y,x,targets)
        tot=sum(W[k]*T[k] for k in W);ref,_=ref_loss(p,y,x,1.)
        torch.testing.assert_close(tot,ref)   # identical to training loss
        cnt['samples']+=len(idx);cnt['good']+=info['good'];cnt['iov']+=info['iov'];cnt['pos']+=info['pos'];angp+=info['ang_pt'];anga+=info['ang_aux']
        G={}
        for k in W:
            raw[k].append((float(T[k]),info['iov'] if k=='bce' else info['good']))
            v=W[k]*T[k]
            gs=torch.autograd.grad(v,params,retain_graph=True,allow_unused=True) if v.requires_grad else [None]*len(params)
            G[k]=flat(gs,params,names)
            active=(info['iov']>0) if k=='bce' else (info['good']>0)
            for g in GROUPS+['all']:
                if active:norms[k][g].append(float(G[k][g].norm()))
                acc[k][g]=G[k][g].detach().clone() if acc[k][g] is None else acc[k][g]+G[k][g]
        for a,b in [('kl','bce'),('kl','dir'),('bce','dir')]:
            for g in ['backbone','direction_head','all']:
                c=cos(G[a][g],G[b][g])
                if c is not None:coss.setdefault(f'{a}|{b}|{g}',[]).append(c)
        del p,G
    def wmean(lst):
        n=sum(w for _,w in lst);return sum(v*w for v,w in lst)/n if n else 0.
    res=dict(name=name,samples=cnt['samples'],spatial_samples=cnt['good'],inout_views=cnt['iov'],inout_positive_rate=cnt['pos']/cnt['iov'] if cnt['iov'] else None,
        raw={k:wmean(raw[k]) for k in W},weighted={k:W[k]*wmean(raw[k]) for k in W},
        grad_norm_per_batch_mean={k:{g:float(np.mean(norms[k][g])) if norms[k][g] else 0. for g in GROUPS+['all']} for k in W},
        grad_norm_of_mean_grad={k:{g:float(acc[k][g].norm()/ (len(indices)/BS)) for g in GROUPS+['all']} for k in W},
        cos_per_batch_mean={k:float(np.mean(v)) for k,v in coss.items()},
        cos_of_mean_grad={f'{a}|{b}|{g}':cos(acc[a][g],acc[b][g]) for a,b in [('kl','bce'),('kl','dir'),('bce','dir')] for g in ['backbone','direction_head','all']},
        angle_deg_point_mean=float(np.mean(angp)) if angp else None,angle_deg_aux_mean=float(np.mean(anga)) if anga else None,seconds=time.time()-t0)
    tot=sum(res['grad_norm_per_batch_mean'][k]['all'] for k in W)
    res['grad_share_all']={k:res['grad_norm_per_batch_mean'][k]['all']/tot for k in W}
    totb=sum(res['grad_norm_per_batch_mean'][k]['backbone'] for k in W)
    res['grad_share_backbone']={k:res['grad_norm_per_batch_mean'][k]['backbone']/totb for k in W}
    print('LW_DIAG',json.dumps(res),flush=True);return res

def pick(n_total,rng_seed=SEED):
    return np.sort(np.random.default_rng(rng_seed).choice(n_total,size=min(N,n_total),replace=False))

def load(model,path):
    c=torch.load(path,map_location='cpu',weights_only=False);model.load_state_dict(c['state_dict']);return c.get('epoch')

results=[];which=sys.argv[1:] or ['gfie','mvgt811','mvgt4f']
torch.set_num_threads(4)
if 'gfie' in which:
    from experiments.gaze_mixed400_best3d_v1 import run as r
    import experiments.gfie_c0400_v1.train as g
    tr=g.Dataset([x for x in g.ROWS if x['split']=='train'])
    ind=pick(len(tr.rows));d=O/'gfie_c0400_v1/runs/kl/seed42'
    for tag,ck in [('init',None),('best_loss',d/'best_loss.pt'),('last',d/'last.pt')]:
        m,_,_=r.build_model('C0400',SEED);ep=0 if ck is None else load(m,ck)
        res=diag(f'GFIE/{tag}',m,tr,ind,r.targets,r.loss);res['epoch']=ep;results.append(res);del m;torch.cuda.empty_cache()
if 'mvgt811' in which:
    from experiments.gaze_mixed400_best3d_v1 import run as r,inputs as inp
    rows=inp.rows();tr=[x for x in rows if x['split']=='train']
    td=inp.Dataset(tr,'mixed','C0400',inp.supervision_labels('mixed',tr));ti=td.usable_indices()
    ind=ti[pick(len(ti))];d=O/'gaze_mixed400_best3d_v1/mixed/seed42/C0400'
    for tag,ck in [('init',None),('best_3d',d/'best_3d.pt'),('last',d/'last.pt')]:
        m,_,_=r.build_model('C0400',SEED);ep=0 if ck is None else load(m,ck)
        res=diag(f'MVGT811_s42/{tag}',m,td,ind,r.targets,r.loss);res['epoch']=ep;results.append(res);del m;torch.cuda.empty_cache()
if 'mvgt4f' in which:
    from experiments.gaze_visibility_count_v1 import run as r4
    fold='Commons';rows=r4.ds.rows_for(fold);tr=[x for x in rows if x['split']=='train']
    td=r4.Dataset(tr,fold,'C0400',r4.supervision_labels(fold,tr));ti=td.usable_indices()
    ind=ti[pick(len(ti))];d=O/'gaze_visibility_count_v1/Commons/seed42/C0400'
    for tag,ck in [('init',None),('best',d/'best.pt'),('last',d/'last.pt')]:
        m,_,_=r4.build_model('C0400',SEED);ep=0 if ck is None else load(m,ck)
        res=diag(f'MVGT4F_Commons_s42/{tag}',m,td,ind,r4.targets,r4.loss);res['epoch']=ep;results.append(res);del m;torch.cuda.empty_cache()
json.dump(results,open(OUTD/('diag_'+'_'.join(which)+'.json'),'w'),indent=1)
print('LW_DIAG_DONE',flush=True)
