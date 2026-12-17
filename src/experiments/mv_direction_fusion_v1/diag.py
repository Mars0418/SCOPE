"""MVDir diagnostics (CPU, read-only on inputs): grouped errors geo vs geo_gat, learning-curve shape, and linear probes on frozen GaT
features for per-view direction correction. Probes fit only on each fold's train+val scenes, evaluated on the held-out scene."""
import json,collections,numpy as np
from pathlib import Path
from cvgte import factorial_train as ft, factorial_inputs as fi
from cvgte.direction_lookat import lookat_rotation,crop_centre_ray,GAT_BASIS
from cvgte.training import read_jsonl
R=fi.ROOT;B=R/'outputs/mv_direction_fusion_v1';OUT=B/'diagnostics';OUT.mkdir(exist_ok=True)
LAB={r['sample_id']:r for r in read_jsonl(ft.ds.V2/'evaluation_only.jsonl')}
DA={json.loads(l)['sid']:json.loads(l) for l in open(R/'outputs/direction_posterior_da_v1/per_sample.jsonl')}
u=lambda v:v/np.linalg.norm(v);ang=lambda a,b:float(np.degrees(np.arccos(np.clip(u(a)@u(b),-1,1))))
folds=list(fi.FOLDS);rep={}
# ---------- 1. grouped per-sample errors
P={}
for v in ['geo','geo_gat','geo_gat_ctx']:
    for f in folds:
        for s in [42,43]:
            for l in open(B/'runs'/f/v/f'seed{s}'/'predictions.jsonl'):
                p=json.loads(l);P.setdefault((v,p['sid']),[]).append(p['err'])
W1={}
for f in folds:
    for l in open(B/'runs'/f/'geo'/'seed42'/'predictions.jsonl'):
        p=json.loads(l);W1[p['sid']]=p['w1_err']
sids=sorted(W1)
def boxsize(sid):
    z=np.load(B/'features'/(sid.replace('/','__')+'.npz'));b=z['boxes_undist']
    return float(np.median(np.sqrt((b[:,2]-b[:,0])*(b[:,3]-b[:,1])))) if len(b) else np.nan
BS={s:boxsize(s) for s in sids};q=np.nanpercentile(list(BS.values()),[33,67])
groups=dict(
  n_facing={s:min(DA[s]['n_facing'],3) for s in sids if s in DA},
  box_tercile={s:int(np.searchsorted(q,BS[s])) for s in sids},
  scene={s:s.split('/')[0] for s in sids})
g1={}
for gname,gm in groups.items():
    g1[gname]={}
    for k in sorted(set(gm.values())):
        ss=[s for s in sids if gm.get(s)==k]
        g1[gname][str(k)]=dict(n=len(ss),W1=float(np.mean([W1[s] for s in ss])),
            **{v:float(np.mean([np.mean(P[(v,s)]) for s in ss])) for v in ['geo','geo_gat','geo_gat_ctx']})
rep['grouped']=g1;rep['box_tercile_edges_px']=q.tolist()
# ---------- 2. learning curves
lc={}
for v in ['geo','geo_gat','geo_gat_ctx']:
    rows=[]
    for f in folds:
        for s in [42,43]:
            h=json.load(open(B/'runs'/f/v/f'seed{s}'/'result.json'))['history']
            a=[x['val_angle'] for x in h];n=[x['val_nll'] for x in h]
            rows.append(dict(ep0=a[0],best=min(a),best_ep=int(np.argmin(a)),last=a[-1],nll_best_ep=int(np.argmin(n)),epochs=len(a)))
    lc[v]={k:float(np.mean([r[k] for r in rows])) for k in rows[0]}
rep['val_angle_curve_mean_over_runs']=lc
# ---------- 3. per-view probes
rows={}
for f in folds:
    for r in ft.ds.rows_for(f):rows[r['sample_id']]=r
V=[]
for sid in sids:
    lab=LAB.get(sid,{}).get('target_3d') or {}
    if not lab.get('valid'):continue
    c=None
    for f in folds:
        try:c=fi.cached(f,sid);break
        except Exception:pass
    E=np.array(c['eye_xyz'],float);d=u(np.array(lab['xyz_m'])-E)
    z=np.load(B/'features'/(sid.replace('/','__')+'.npz'));row=rows[sid]
    with np.load(row['cache_path']) as q2:RT=q2['RT'].astype(float)
    for j,i in enumerate(z['ids']):
        view=row['views'][i];Rm,t=RT[i,:,:3],RT[i,:,3];A=lookat_rotation(crop_centre_ray(view))@GAT_BASIS
        g=u(Rm.T@u(A@u(z['gat_dir'][j])));C=-Rm.T@t;toc=u(C-E)
        up=np.array([0,0,1.]);x=u(np.cross(up,g)) if abs(g[2])<.95 else u(np.cross([1.,0,0],g));y=np.cross(g,x)
        x1,y1,x2,y2=view['head_bbox_xyxy']
        V.append(dict(sid=sid,scene=sid.split('/')[0],err=ang(g,d),res=[float(d@x),float(d@y)],g=g,x=x,y=y,d=d,
            geo=[g@toc,(g@toc)**2,np.log(max((x2-x1)*(y2-y1),1))/2,np.log(np.linalg.norm(C-E))],feat=z['gat_pooled'][j].astype(np.float32),ctx=z['ctx_siglip'][j].astype(np.float32)))
def ridge(Xtr,Ytr,Xte,lam):
    mu,sd=Xtr.mean(0),Xtr.std(0)+1e-6;Xa=(Xtr-mu)/sd;Xb=(Xte-mu)/sd
    Xa=np.c_[Xa,np.ones(len(Xa))];Xb=np.c_[Xb,np.ones(len(Xb))]
    Wt=np.linalg.solve(Xa.T@Xa+lam*np.eye(Xa.shape[1]),Xa.T@Ytr);return Xb@Wt
probe={}
for name,fx in [('geometry',lambda v:np.array(v['geo'])),('gat_feat',lambda v:v['feat']),('gat+geo',lambda v:np.r_[v['feat'],v['geo']]),('ctx',lambda v:v['ctx'])]:
    out=collections.defaultdict(list)
    for f in folds:
        tr=[v for v in V if v['scene']!=f];te=[v for v in V if v['scene']==f]
        Xtr=np.stack([fx(v) for v in tr]);Xte=np.stack([fx(v) for v in te])
        # choose lambda on a held-out scene inside training (leave-one-of-three)
        best=None
        for lam in [1e1,1e2,1e3,1e4,1e5]:
            sc=[]
            for g in set(v['scene'] for v in tr):
                a=[k for k,v in enumerate(tr) if v['scene']!=g];b=[k for k,v in enumerate(tr) if v['scene']==g]
                pr=ridge(Xtr[a],np.array([tr[k]['res'] for k in a]),Xtr[b],lam)
                sc.append(np.mean([ang(tr[k]['g']+p[0]*tr[k]['x']+p[1]*tr[k]['y'],tr[k]['d']) for k,p in zip(b,pr)]))
            best=(lam,np.mean(sc)) if best is None or np.mean(sc)<best[1] else best
        lam=best[0];pr=ridge(Xtr,np.array([v['res'] for v in tr]),Xte,lam)
        before=[v['err'] for v in te];after=[ang(v['g']+p[0]*v['x']+p[1]*v['y'],v['d']) for v,p in zip(te,pr)]
        # error-magnitude probe (R^2 of per-view GaT error)
        pe=ridge(Xtr,np.array([[v['err']] for v in tr]),Xte,lam)[:,0];yt=np.array(before)
        r2=1-((pe-yt)**2).sum()/((yt-yt.mean())**2).sum();rho=float(np.corrcoef(pe,yt)[0,1])
        out['before'].append(np.mean(before));out['after'].append(np.mean(after));out['err_r2'].append(r2);out['err_corr'].append(rho);out['lam'].append(lam)
    probe[name]={k:(float(np.mean(v)) if k!='lam' else v) for k,v in out.items()}|{'per_fold_after':[round(x,2) for x in out['after']]}
# constant-bias baseline (mean residual from training scenes)
cb=[]
for f in folds:
    tr=[v for v in V if v['scene']!=f];te=[v for v in V if v['scene']==f];m=np.mean([v['res'] for v in tr],0)
    cb.append(np.mean([ang(v['g']+m[0]*v['x']+m[1]*v['y'],v['d']) for v in te]))
probe['constant_bias']=dict(after=float(np.mean(cb)))
rep['per_view_probe']=probe;rep['n_views']=len(V);rep['n_samples']=len({v['sid'] for v in V})
json.dump(rep,open(OUT/'diagnostics.json','w'),indent=1);print(json.dumps(rep,indent=1))
