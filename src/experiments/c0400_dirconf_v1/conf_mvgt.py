"""MVGT per-fold direction confidence (input-only features; fitted on the fold's TRAIN split only; val used for model choice; test only reported)."""
import sys,json,time,numpy as np
from multiprocessing import Pool
from cvgte import factorial_inputs as fi,factorial_train as ft,w_series as w1
from cvgte.direction_lookat import lookat_rotation,crop_centre_ray,GAT_BASIS
from cvgte.training import read_jsonl,atomic_json
from experiments.c0400_dirconf_v1 import conf_common as cc
ROOT=fi.ROOT;OUT=ROOT/'outputs/c0400_dirconf_v1/mvgt';OUT.mkdir(parents=True,exist_ok=True)
LAB={r['sample_id']:r for r in read_jsonl(ft.ds.V2/'evaluation_only.jsonl')}
RAW=w1.raw_table()
unit=lambda v:v/np.linalg.norm(v)
ang=lambda a,b:float(np.degrees(np.arccos(np.clip(unit(a)@unit(b),-1,1))))
NAMES=['log_n_views','n_facing','cospsi_mean','cospsi_max','lognorm_mean','lognorm_max','logbox_mean','logbox_max','trunc_mean','logdist_mean',
       'outlier_mean','outlier_max','resultant_len','outlier_of_strongest_view']
def one(args):
    fold,row=args;sid=row['sample_id']
    try:c=fi.cached(fold,sid)
    except Exception:return None
    E=np.array(c['eye_xyz'],float);d=np.array(c['direction_world'],float);scale=float(c['scene_scale_m'])
    with np.load(row['feature_cache_path']) as z:gat,head=z['camera_directions_gat'],z['head_available']
    with np.load(row['cache_path']) as z:RT=z['RT'].astype(float)
    norms=np.linalg.norm(np.asarray(RAW[sid]['raw'],float),axis=1);ids=np.flatnonzero(head);V=[]
    for j,i in enumerate(ids):
        R,t=RT[i,:,:3],RT[i,:,3];view=row['views'][i];A=lookat_rotation(crop_centre_ray(view))@GAT_BASIS
        g=unit(R.T@unit(A@unit(gat[j])));C=-R.T@t;toc=unit(C-E);box=view.get('head_bbox_xyxy');Wd,Hd=view['width'],view['height']
        if box is not None:bw,bh=box[2]-box[0],box[3]-box[1];tr=float(box[0]<=2 or box[1]<=2 or box[2]>=Wd-2 or box[3]>=Hd-2)
        else:bw=bh=0.;tr=1.
        V.append(dict(g=g,cospsi=float(g@toc),lognorm=float(np.log(norms[j])),logbox=float(np.log(max(bw*bh,1.))/2),trunc=tr,logdist=float(np.log(np.linalg.norm(C-E)/scale)),out=ang(g,d)))
    if not V:return None
    G=np.array([v['g'] for v in V]);a=lambda k:np.array([v[k] for v in V])
    f=[np.log(len(V)),float((a('cospsi')>0).sum()),a('cospsi').mean(),a('cospsi').max(),a('lognorm').mean(),a('lognorm').max(),a('logbox').mean(),a('logbox').max(),
       a('trunc').mean(),a('logdist').mean(),a('out').mean()/30,a('out').max()/30,float(np.linalg.norm(G.mean(0))),
       a('out')[int(np.argmax(a('lognorm')))]/30]
    T=LAB.get(sid,{}).get('target_3d') or {}
    err=ang(d,np.array(T['xyz_m'])-E) if T.get('valid') else None
    return dict(sid=sid,split=row['split'],f=f,err=err)
if __name__=='__main__':
    t0=time.time();summary={}
    for fold in fi.FOLDS:
        rows=ft.ds.rows_for(fold)
        with Pool(int(sys.argv[1]) if len(sys.argv)>1 else 8) as p:S=[s for s in p.map(one,[(fold,r) for r in rows],chunksize=8) if s]
        F=np.array([s['f'] for s in S],float);sp=np.array([s['split'] for s in S])
        mu,sd=cc.standardizer(F[sp=='train']);Fz=(F-mu)/sd
        err=np.array([np.nan if s['err'] is None else s['err'] for s in S]);ok=np.isfinite(err)
        tr=(sp=='train')&ok;va=(sp=='val')&ok;te=(sp=='test')&ok
        cand={}
        for kind in ['lin','mlp']:
            m=cc.fit(Fz[tr],err[tr],kind);cand[kind]=(m,cc.report(cc.predict(m,Fz[va]),err[va])['nll'])
        kind=min(cand,key=lambda k:cand[k][1]);m=cand[kind][0]
        logk=cc.predict(m,Fz);logk[np.flatnonzero(tr)]=cc.crossfit(Fz[tr],err[tr],kind)   # train samples: cross-fitted
        ref_mu,ref_sd=float(logk[sp=='train'].mean()),float(logk[sp=='train'].std())
        conf={s['sid']:dict(logk=float(l),c=float(np.clip((l-ref_mu)/ref_sd,-3,3))) for s,l in zip(S,logk)}
        rep=dict(kind=kind,val_nll={k:v[1] for k,v in cand.items()},features=NAMES,feature_mean=mu.tolist(),feature_sd=sd.tolist(),
            weights_lin=m.lin.weight.detach().numpy().ravel().tolist(),standardize=dict(logk_mean=ref_mu,logk_std=ref_sd),
            train_crossfit=cc.report(logk[tr],err[tr]),val=cc.report(logk[va],err[va]),test=cc.report(logk[te],err[te]),missing=len(rows)-len(S))
        atomic_json(OUT/f'confidence_{fold}.json',dict(fold=fold,report=rep,confidence=conf,
            per_sample=[dict(sid=s['sid'],split=s['split'],err=s['err'],logk=conf[s['sid']]['logk']) for s in S]))
        summary[fold]=rep;print(fold,kind,json.dumps(rep['test']),round(time.time()-t0),flush=True)
    atomic_json(OUT/'confidence_summary.json',summary)
