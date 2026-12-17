"""GFIE direction confidence (single view). Input-only features: psi, GaT raw norm, head-box size, truncation, camera-eye distance,
GaT direction in camera frame, optional SigLIP2 head-region pooled feature (PCA-16, train-fit). Fit on GFIE train only; val picks variant."""
import sys,json,time,numpy as np
from multiprocessing import Pool
sys.path.insert(0,'/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project/src')
from experiments.gfie_c0400_v1.common import *
from experiments.c0400_dirconf_v1 import conf_common as cc
from cvgte.training import atomic_json,read_jsonl
OUT=ROOT/'outputs/c0400_dirconf_v1/gfie';OUT.mkdir(parents=True,exist_ok=True)
unit=lambda v:v/np.linalg.norm(v)
ang=lambda a,b:float(np.degrees(np.arccos(np.clip(unit(a)@unit(b),-1,1))))
GEO=['cospsi','cospsi2','lognorm','logbox','aspect','trunc','logdist','gx','gy','gz','box_cx','box_cy']
def one(row):
    sid=row['sample_id'];z=np.load(input_path(sid));f=np.load(feat_path(sid))
    E=z['eye_xyz'].astype(float);d=z['direction_world'].astype(float);raw=f['gat_raw'].astype(float)
    x1,y1,x2,y2=row['head_bbox_xyxy'];w,h=max(x2-x1,1),max(y2-y1,1)
    cos=float(unit(d)@unit(-E));tr=float(x1<=2 or y1<=2 or x2>=W0-2 or y2>=H0-2)
    geo=[cos,cos*cos,np.log(np.linalg.norm(raw)),np.log(w*h)/2,np.log(w/h),tr,np.log(np.linalg.norm(E)),*unit(d),(x1+x2)/2/W0,(y1+y2)/2/H0]
    sem=f['semantic'].astype(np.float32);C,Hs,Ws=sem.shape
    a,b=int(np.floor(x1/W0*Ws)),int(np.ceil(x2/W0*Ws));c,e=int(np.floor(y1/H0*Hs)),int(np.ceil(y2/H0*Hs))
    face=sem[:,max(c,0):max(e,c+1),max(a,0):max(b,a+1)].mean((1,2))
    err=ang(d,np.array(row['target_cm'])-E)
    return dict(sid=sid,split=row['split'],geo=geo,face=face,err=err)
if __name__=='__main__':
    t0=time.time()
    AUD={x['sample_id']:x for x in read_jsonl(ROOT/'outputs/gfie_c0400_v1/input_audit.jsonl')}
    rows=[r for r in json.load(open(ROOT/'outputs/gfie_c0400_v1/manifest.json')) if AUD.get(r['sample_id'],{}).get('usable')]
    with Pool(int(sys.argv[1]) if len(sys.argv)>1 else 8) as p:S=p.map(one,rows,chunksize=16)
    print('features',len(S),round(time.time()-t0),flush=True)
    sp=np.array([s['split'] for s in S]);err=np.array([s['err'] for s in S]);tr,va,te=sp=='train',sp=='val',sp=='test'
    Fg=np.array([s['geo'] for s in S]);Ff=np.array([s['face'] for s in S])
    fm=Ff[tr].mean(0);U,Sv,Vt=np.linalg.svd(Ff[tr]-fm,full_matrices=False);P=(Ff-fm)@Vt[:16].T   # PCA on train only
    feats={'geo':Fg,'geo_face':np.concatenate([Fg,P],1)}
    cand={}
    for name,F in feats.items():
        mu,sd=cc.standardizer(F[tr]);Fz=(F-mu)/sd
        for kind in ['lin','mlp']:
            m=cc.fit(Fz[tr],err[tr],kind);cand[(name,kind)]=dict(m=m,Fz=Fz,val=cc.report(cc.predict(m,Fz[va]),err[va]))
            print(name,kind,'val',json.dumps(cand[(name,kind)]['val']),flush=True)
    best=min(cand,key=lambda k:cand[k]['val']['nll']);m,Fz=cand[best]['m'],cand[best]['Fz']
    logk=cc.predict(m,Fz);logk[np.flatnonzero(tr)]=cc.crossfit(Fz[tr],err[tr],best[1])
    ref_mu,ref_sd=float(logk[tr].mean()),float(logk[tr].std())
    conf={s['sid']:dict(logk=float(l),c=float(np.clip((l-ref_mu)/ref_sd,-3,3))) for s,l in zip(S,logk)}
    rep=dict(choice=list(best),val_all={f'{a}/{b}':v['val'] for (a,b),v in cand.items()},geo_features=GEO,standardize=dict(logk_mean=ref_mu,logk_std=ref_sd),
        train_crossfit=cc.report(logk[tr],err[tr]),val=cc.report(logk[va],err[va]),test=cc.report(logk[te],err[te]))
    # also report the geometry-only linear model on test for transparency
    g=cand[('geo','lin')];rep['test_geo_lin']=cc.report(cc.predict(g['m'],g['Fz'][te]),err[te])
    atomic_json(OUT/'confidence.json',dict(report=rep,confidence=conf,per_sample=[dict(sid=s['sid'],split=s['split'],err=s['err'],logk=conf[s['sid']]['logk']) for s in S]))
    print(json.dumps({k:rep[k] for k in ['choice','val','test','test_geo_lin']},indent=1),round(time.time()-t0),flush=True)
