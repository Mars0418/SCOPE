"""D-A: offline comparison of direction fusion (GaT+W1 vs calibrated vMF posterior). No GT is used as input;
GT direction (head-box eye -> GT target) is only the fitting target on training scenes and the test metric."""
import os,sys,json,math,time
import numpy as np,torch
from multiprocessing import Pool
from cvgte import factorial_inputs as fi, factorial_train as ft, w_series as w1
from cvgte.direction_lookat import lookat_rotation,crop_centre_ray,GAT_BASIS
from cvgte.training import read_jsonl
ROOT=fi.ROOT;OUT=ROOT/'outputs/direction_posterior_da_v1';OUT.mkdir(parents=True,exist_ok=True)
LAB={r['sample_id']:r for r in read_jsonl(ft.ds.V2/'evaluation_only.jsonl')}
unit=lambda v:v/np.linalg.norm(v)
def angle(a,b):return float(np.degrees(np.arccos(np.clip(unit(a)@unit(b),-1,1))))

def sample_views(job):
    """Per-view camera-frame GaT vectors, world directions and input-only features for one sample (fold-independent)."""
    row=job;sid=row['sample_id']
    c=None
    for f in fi.FOLDS:
        try:c=fi.cached(f,sid);break
        except Exception:pass
    if c is None:return None
    E=np.array(c['eye_xyz'],float);scale=float(c['scene_scale_m'])
    with np.load(row['feature_cache_path']) as z:gat,head=z['camera_directions_gat'],z['head_available']
    with np.load(row['cache_path']) as z:RT=z['RT'].astype(float)
    raw=np.asarray(w1.raw_table()[sid]['raw'],float);norms=np.linalg.norm(raw,axis=1)
    ids=np.flatnonzero(head);V=[]
    for j,i in enumerate(ids):
        R,t=RT[i,:,:3],RT[i,:,3];view=row['views'][i]
        A=lookat_rotation(crop_centre_ray(view))@GAT_BASIS       # camera-frame vector g_cam = A @ gat
        gc=unit(A@unit(gat[j]));g=unit(R.T@gc);C=-R.T@t;toc=unit(C-E)
        box=view.get('head_bbox_xyxy');Wd,Hd=view['width'],view['height']
        if box is not None:
            bw,bh=(box[2]-box[0]),(box[3]-box[1]);trunc=float(box[0]<=2 or box[1]<=2 or box[2]>=Wd-2 or box[3]>=Hd-2)
        else:bw=bh=0.;trunc=1.
        V.append(dict(cam=int(i),A=A.tolist(),gat=unit(gat[j]).tolist(),R=R.tolist(),g=g.tolist(),cospsi=float(g@toc),
            lognorm=float(np.log(norms[j])),logbox=float(np.log(max(bw*bh,1.))/2),trunc=trunc,
            logdist=float(np.log(np.linalg.norm(C-E)/scale))))
    T=LAB.get(sid,{}).get('target_3d') or {}
    tgt=unit(np.array(T['xyz_m'])-E).tolist() if T.get('valid') else None
    return dict(sid=sid,scene=row['scene'],eye=E.tolist(),views=V,target_dir=tgt)

def features(S):
    """per-view feature matrix (input-only) incl. leave-one-out disagreement with equal-weight mean of other views"""
    G=np.array([v['g'] for v in S['views']]);n=len(G);F=[]
    for k,v in enumerate(S['views']):
        others=np.delete(G,k,0)
        dis=np.degrees(np.arccos(np.clip(unit(others.sum(0))@G[k],-1,1))) if n>1 and np.linalg.norm(others.sum(0))>1e-6 else 0.
        F.append([1.,v['cospsi'],v['cospsi']**2,v['lognorm'],v['logbox'],v['trunc'],v['logdist'],dis/30.,(dis/30.)**2,np.log(n)])
    return np.array(F,np.float32)

def logC3(k):  # log normaliser of 3D vMF, stable
    return torch.log(k)-math.log(2*math.pi)-torch.log1p(-torch.exp(-2*k))-k

def pack(SS,mu=None,sd=None):
    N=len(SS);V=6;nf=10
    G=np.zeros((N,V,3),np.float32);A=np.zeros((N,V,3,3),np.float32);GT=np.zeros((N,V,3),np.float32);R=np.zeros((N,V,3,3),np.float32)
    F=np.zeros((N,V,nf),np.float32);M=np.zeros((N,V),bool);D=np.zeros((N,3),np.float32)
    for i,s in enumerate(SS):
        f=features(s);n=len(f);F[i,:n]=f;M[i,:n]=True
        G[i,:n]=[v['g'] for v in s['views']];A[i,:n]=[v['A'] for v in s['views']];GT[i,:n]=[v['gat'] for v in s['views']];R[i,:n]=[v['R'] for v in s['views']]
        D[i]=s['target_dir'] if s['target_dir'] is not None else 0
    if mu is None:
        X=F[M];mu=X.mean(0);sd=X.std(0)+1e-6;mu[0]=0;sd[0]=1
    F=(F-mu)/sd;F[...,0]=1;F[~M]=0
    t=lambda x:torch.tensor(x)
    return dict(G=t(G),A=t(A),GT=t(GT),R=t(R),F=t(F),M=t(M),D=t(D)),mu,sd

class Fusion(torch.nn.Module):
    def __init__(self,nf,kind):
        super().__init__();self.kind=kind
        self.lin=torch.nn.Linear(nf,1,bias=False);torch.nn.init.zeros_(self.lin.weight)
        with torch.no_grad():self.lin.weight[0,0]=math.log(30.)
        if 'mlp' in kind:
            self.mlp=torch.nn.Sequential(torch.nn.Linear(nf,16),torch.nn.Tanh(),torch.nn.Linear(16,1));torch.nn.init.zeros_(self.mlp[2].weight);torch.nn.init.zeros_(self.mlp[2].bias)
        self.rot=torch.nn.Parameter(torch.zeros(3)) if 'bias' in kind else None
        self.logit_in=torch.nn.Parameter(torch.tensor(3.)) if 'robust' in kind else None
    def forward(self,B):
        z=self.lin(B['F'])[...,0]
        if hasattr(self,'mlp'):z=z+self.mlp(B['F'])[...,0]
        k=torch.exp(z.clamp(-6,8))*B['M']
        g=B['G']
        if self.rot is not None:
            th=self.rot;K=torch.stack([torch.stack([0*th[0],-th[2],th[1]]),torch.stack([th[2],0*th[0],-th[0]]),torch.stack([-th[1],th[0],0*th[0]])])
            Rb=torch.linalg.matrix_exp(K)
            gc=torch.einsum('ij,nvj->nvi',Rb,torch.einsum('nvij,nvj->nvi',B['A'],B['GT']));gc=gc/gc.norm(dim=-1,keepdim=True).clamp_min(1e-6)
            g=torch.einsum('nvji,nvj->nvi',B['R'],gc)*B['M'][...,None]
        w=k
        if self.logit_in is not None:
            p0=torch.sigmoid(self.logit_in)
            for _ in range(2):
                m=(w[...,None]*g).sum(1);mu=m/m.norm(dim=-1,keepdim=True).clamp_min(1e-6)
                kk=k.clamp_min(1e-3)
                lin=torch.log(p0)+logC3(kk)+kk*(g*mu[:,None]).sum(-1);lout=torch.log(1-p0)-math.log(4*math.pi)
                w=k*torch.sigmoid(lin-lout)
        m=(w[...,None]*g).sum(1);kap=m.norm(dim=-1).clamp_min(1e-3);return m/kap[:,None],kap

def vmf_cdf(kap,ang_deg):  # P(angle <= a) for 3D vMF
    c=1-np.cos(np.radians(ang_deg));return (1-np.exp(-kap*c))/(1-np.exp(-2*kap))

def evaluate(pred,S,kap=None):
    e=angle(pred,S['target_dir']);r=dict(err=e)
    if kap is not None:
        r['kappa']=float(kap);r['nll']=float(-(math.log(kap)-math.log(2*math.pi)-math.log1p(-math.exp(-2*kap))-kap)-kap*math.cos(math.radians(e)))
        r['cdf']=float(vmf_cdf(kap,e))
    return r

def fit(model,B,steps=400):
    opt=torch.optim.Adam(model.parameters(),lr=.03)
    for _ in range(steps):
        opt.zero_grad();mu,kap=model(B)
        loss=-(logC3(kap)+kap*(mu*B['D']).sum(-1)).mean()+1e-3*sum((p**2).sum() for p in model.parameters())
        loss.backward();opt.step()
    return model

def global_kappa(errs):  # MLE of single kappa for a fixed-mean predictor
    best=None
    for k in np.exp(np.linspace(0,7,400)):
        nll=-(np.log(k)-np.log(2*np.pi)-np.log1p(-np.exp(-2*k))-k)-k*np.cos(np.radians(errs))
        v=nll.mean();best=(k,v) if best is None or v<best[1] else best
    return best[0]

if __name__=='__main__':
    torch.set_num_threads(4);t0=time.time()
    rows={}
    for f in fi.FOLDS:
        for r in ft.ds.rows_for(f):rows[r['sample_id']]=r
    with Pool(12) as p:SS=[s for s in p.map(sample_views,list(rows.values()),chunksize=8) if s]
    SS=[s for s in SS if s['views'] and s['target_dir'] is not None]
    # sanity: equal reproduction of cached W1 direction
    split={f:{r['sample_id']:r['split'] for r in ft.ds.rows_for(f)} for f in fi.FOLDS}
    results={};per=[]
    variants=['W1','equal','vmf_lin','vmf_lin_robust','vmf_lin_robust_bias','vmf_mlp_robust_bias','oracle_best_view']
    for fold in fi.FOLDS:
        train=[s for s in SS if split[fold].get(s['sid']) in ('train','val')];test=[s for s in SS if split[fold].get(s['sid'])=='test']
        Btr,mu_,sd_=pack(train);Bte,_,_=pack(test,mu_,sd_)
        w1dir={s['sid']:np.array(fi.cached(fold,s['sid'])['direction_world'],float) for s in train+test}
        kW1=global_kappa(np.array([angle(w1dir[s['sid']],s['target_dir']) for s in train]))
        eq=lambda s:unit(np.sum([v['g'] for v in s['views']],0))
        kEq=global_kappa(np.array([angle(eq(s),s['target_dir']) for s in train]))
        models={};outs={}
        for kind in ['vmf_lin','vmf_lin_robust','vmf_lin_robust_bias','vmf_mlp_robust_bias']:
            torch.manual_seed(0);models[kind]=fit(Fusion(Btr['F'].shape[-1],kind),Btr)
            with torch.no_grad():outs[kind]=[x.numpy() for x in models[kind](Bte)]
        for i,s in enumerate(test):
            rec=dict(sid=s['sid'],fold=fold,n_views=len(s['views']),n_facing=int(sum(v['cospsi']>0 for v in s['views'])))
            rec['W1']=evaluate(w1dir[s['sid']],s,kW1);rec['equal']=evaluate(eq(s),s,kEq)
            for kind in models:
                mu,kap=outs[kind][0][i],outs[kind][1][i];rec[kind]=evaluate(mu,s,kap);rec[kind]['dir']=mu.tolist()
            rec['oracle_best_view']=dict(err=min(angle(v['g'],s['target_dir']) for v in s['views']))
            per.append(rec)
        print(fold,len(train),len(test),'done',round(time.time()-t0),flush=True)
        torch.save(dict(models={k:m.state_dict() for k,m in models.items()},feat_mu=mu_,feat_sd=sd_),OUT/f'models_{fold}.pt')
    with open(OUT/'per_sample.jsonl','w') as f:
        for r in per:f.write(json.dumps(r)+'\n')
    summ={}
    for fold in fi.FOLDS+['macro']:
        rs=[r for r in per if r['fold']==fold] if fold!='macro' else None
        if fold=='macro':
            summ['macro']={v:{k:float(np.mean([summ[f][v][k] for f in fi.FOLDS])) for k in summ[fi.FOLDS[0]][v]} for v in variants};continue
        summ[fold]={}
        for v in variants:
            e=np.array([r[v]['err'] for r in rs]);d=dict(mean=float(e.mean()),median=float(np.median(e)),lt5=float((e<5).mean()),n=len(e))
            if 'nll' in rs[0][v]:
                cdf=np.array([r[v]['cdf'] for r in rs]);d.update(nll=float(np.mean([r[v]['nll'] for r in rs])),cov68=float((cdf<=.68).mean()),cov95=float((cdf<=.95).mean()))
                kap=np.array([r[v]['kappa'] for r in rs]);from scipy.stats import spearmanr
                d['spearman_kappa_vs_err']=float(spearmanr(kap,e).correlation) if kap.std()>0 else None
            summ[fold][v]=d
    # by number of views predicted to face a camera
    by={}
    for r in per:by.setdefault(min(r['n_facing'],3),[]).append(r)
    summ['by_n_facing']={str(k):{v:float(np.mean([r[v]['err'] for r in rs])) for v in variants}|{'n':len(rs)} for k,rs in sorted(by.items())}
    json.dump(summ,open(OUT/'summary.json','w'),indent=1)
    print(json.dumps(summ['macro'],indent=1));print(json.dumps(summ['by_n_facing'],indent=1))
