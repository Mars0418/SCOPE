"""R5z smoke (2026-11-03, Mars): R5 ray density, but each ray takes the STRICT first intersection from an eye-centred z-buffer
rendered from the FULL-resolution Kinect depth, every valid pixel splatted as a disk of radius k*z/fx (pixel footprint).
z-buffer camera: azimuthal-equidistant map around d0, 0.1 deg/px, theta<=90 deg (1801x1801). Head-zero 15 cm (head points are
not rendered, so rays pass through the head), same radial interval (first hit outside the interval -> the ray yields nothing).
Rays: identical RNG/draws to candidates.ray_select (sigma fitted on train, 90% |N(0,s)| + 10% uniform cap, <=90 deg, seed
ray42:sid), dedupe by point, stop at 400. Labels used ONLY for statistics. No training, nothing written into inputs.
python -m experiments.c0500_ray_v1.zbuf_smoke NPROC"""
import sys,time,json,hashlib
import numpy as np
from experiments.c0500_ray_v1.common import *
from experiments.c0500_ray_v1 import gfie,candidates as cand
from experiments.c0500_ray_v1.vis_batch2 import cloud_of
from experiments.c0500_ray_v1.vis_occl import occ,unseen,cloud_stride
from experiments.gfie_c0400_v1 import common as gf
V=OUT/'vis_batch2';RES=.1;TH=90.;NP=int(2*TH/RES)+1;RMAX=10;BASE=OUT/'inputs/GFIE/official'
SIGMA=load(OUT/'inputs/GFIE/ray_sigma.json')['sigma_deg'];RAY=cand.RAY
def mapcoords(v,d,r,up):
    t=np.linalg.norm(v,axis=1);u=v/t[:,None];th=np.arccos(np.clip(u@d,-1,1));ph=np.arctan2(u@up,u@r)
    x=np.degrees(th)*np.cos(ph);y=np.degrees(th)*np.sin(ph);return t,th,(x+TH)/RES,(y+TH)/RES
def render(P,eye,d,r,up,k):
    v=P-eye;t,th,px,py=mapcoords(v,d,r,up);keep=np.degrees(th)<=TH+1
    stretch=np.where(th>1e-6,th/np.maximum(np.sin(th),1e-6),1.)
    Rp=np.degrees(k*P[:,2]/gf.FX/t)*stretch/RES;ix=np.round(px).astype(int);iy=np.round(py).astype(int)
    Ri=np.clip(np.ceil(Rp),0,RMAX).astype(int);Rp=np.minimum(Rp,RMAX);K=[];T=[];I=[]
    for R in np.unique(Ri[keep]):
        s=np.flatnonzero(keep&(Ri==R))
        for dx in range(-R,R+1):
            for dy in range(-R,R+1):
                m=s[(dx*dx+dy*dy<=Rp[s]**2+.25)|((dx==0)&(dy==0))];xx=ix[m]+dx;yy=iy[m]+dy;ok=(xx>=0)&(xx<NP)&(yy>=0)&(yy<NP)
                K.append(yy[ok]*NP+xx[ok]);T.append(t[m[ok]]);I.append(m[ok])
    K=np.concatenate(K);T=np.concatenate(T);I=np.concatenate(I);o=np.lexsort((T,K));K,T,I=K[o],T[o],I[o];f=np.r_[True,K[1:]!=K[:-1]]
    zd=np.full(NP*NP,np.inf,np.float32);zi=np.full(NP*NP,-1,np.int64);zd[K[f]]=T[f];zi[K[f]]=I[f]
    own=np.where(keep&(ix>=0)&(ix<NP)&(iy>=0)&(iy<NP),iy.clip(0,NP-1)*NP+ix.clip(0,NP-1),-1)
    return zd,zi,t,own,k*P[:,2]/gf.FX
def rays_pix(sid,d,r,up):
    rng=np.random.default_rng(int.from_bytes(hashlib.sha256(f'ray42:{sid}'.encode()).digest()[:8],'little'))
    mx=np.deg2rad(RAY['max_deg']);s=np.deg2rad(SIGMA)
    for _ in range(RAY['max_rounds']):
        m=RAY['rays_per_round'];uni=rng.random(m)<RAY['uniform_fraction'];th=np.abs(rng.normal(0,s,m))
        while (th>mx).any():kk=th>mx;th[kk]=np.abs(rng.normal(0,s,kk.sum()))
        th[uni]=np.arccos(rng.uniform(np.cos(mx),1,uni.sum()));ph=rng.uniform(0,2*np.pi,m)
        x=np.degrees(th)*np.cos(ph);y=np.degrees(th)*np.sin(ph)
        yield np.clip(np.round((y+TH)/RES).astype(int),0,NP-1)*NP+np.clip(np.round((x+TH)/RES).astype(int),0,NP-1)
def support(pts):
    from cvgte.w3_candidate_study import input_mask
    import cv2
    return pts
def one(arg):
    row,split=arg;sid=row['sample_id'];out=dict(sample_id=sid,split=split)
    try:
        with np.load(BASE/'cache'/key(sid)) as z:c={q:z[q] for q in ['distance_interval_m','direction_world','points_ray','mask_ray']}
        D=gfie.depth_raster(row);eye=np.asarray(row['eye_cm'],float);T=np.asarray(row['target_cm'],float);S=float(np.linalg.norm(eye))
        lo,hi=c['distance_interval_m'];d,r,up=cand._basis(c['direction_world'].astype(float))
        full=cloud_stride(D,1);tE=np.linalg.norm(full-eye,axis=1);nohead=tE>RAY['head_radius_cm'];P=full[nohead];tP=tE[nohead]
        cloud6=cloud_of(row).astype(float);ids6=cand.in_interval(cloud6,eye,c['distance_interval_m'])
        ids6=ids6[np.linalg.norm(cloud6[ids6]-eye,axis=1)>RAY['head_radius_cm']]
        out['cloud_full']=int(len(full));out['cloud_render']=int(len(P))
        # old R5 rule: GT and near-GT points
        v6=cloud6[ids6];vis6,_=cand.visible_ids(cloud6,eye,S,ids6);vs=np.zeros(len(cloud6),bool);vs[vis6]=True
        gth,_=occ(T[None],eye,v6,3,.02,S);out['old_gt_occluded']=bool(gth[0])
        for rad in [5,10]:
            m=np.linalg.norm(cloud6[ids6]-T,axis=1)<=rad;out[f'old_removed_{rad}cm']=float((~vs[ids6[m]]).mean()) if m.any() else None;out[f'old_n_{rad}cm']=int(m.sum())
        R5=c['points_ray'][c['mask_ray']].astype(float)
        out['R5']=dict(n=int(len(c['points_ray'])),supported=int(c['mask_ray'].sum()),nearest=float(np.linalg.norm(R5-T,axis=1).min()),near_eye_50cm=float((np.linalg.norm(R5-eye,axis=1)<50).mean()))
        for k in [1.,1.5]:
            t0=time.time();zd,zi,t,own,rad_w=render(P,eye,d,r,up,k);tr=time.time()-t0
            inint=(t>=lo)&(t<=hi);visible=(own>=0)&(t<=zd[np.maximum(own,0)]+1.+2*rad_w)
            tT,_,pxT,pyT=mapcoords((T-eye)[None],d,r,up);pT=int(np.clip(round(pyT[0]),0,NP-1)*NP+np.clip(round(pxT[0]),0,NP-1))
            o=dict(render_s=tr,gt_occluded_2cm=bool(tT[0]>zd[pT]+2.),gt_occluded_5cm=bool(tT[0]>zd[pT]+5.),gt_zbuf_gap_cm=float(tT[0]-zd[pT]) if np.isfinite(zd[pT]) else None)
            for rr in [5,10]:
                m=(np.linalg.norm(P-T,axis=1)<=rr)&inint;o[f'removed_{rr}cm']=float((~visible[m]).mean()) if m.any() else None;o[f'n_{rr}cm']=int(m.sum())
            t1=time.time();chosen=[];seen=set();rays=hits=0
            for pix in rays_pix(sid,d,r,up):
                for q in zi[pix]:
                    rays+=1
                    if q>=0 and lo<=t[q]<=hi:
                        hits+=1
                        if q not in seen:seen.add(q);chosen.append(q)
                    if len(chosen)>=BUDGET:break
                if len(chosen)>=BUDGET:break
            pts=P[np.array(chosen,int)];o['ray_s']=time.time()-t1;o['rays']=rays;o['hits']=hits;o['n']=len(pts)
            o['nearest']=float(np.linalg.norm(pts-T,axis=1).min()) if len(pts) else None;o['near_eye_50cm']=float((np.linalg.norm(pts-eye,axis=1)<50).mean()) if len(pts) else None
            if k==1.:
                Ci=cloud6[ids6];dense=cloud_stride(D,2)
                b,cnt=occ(pts,eye,Ci,3,.02,S);r1,_=occ(pts,eye,Ci,1,.02,S);m05,_=occ(pts,eye,Ci,3,.005,S);dn,_=occ(pts,eye,dense,3,.02,S)
                us=unseen(pts,eye,D,S);o.update(flag_old=float(b.mean()),flag_rank1=float(r1.mean()),flag_m05=float(m05.mean()),flag_dense=float(dn.mean()),
                    flag_any=float((r1|m05|dn).mean()),sparse_cone=float((cnt<3).mean()),blind=float(us.mean()))
                if split=='vis':o['points']=np.round(pts,1).tolist()
            out[f'k{k:g}']=o
        return out
    except Exception as e:
        import traceback;return dict(sample_id=sid,split=split,error=traceback.format_exc()[-600:])
def main(npr):
    from multiprocessing import Pool
    R=gfie.rows();by={r['sample_id']:r for r in R};vis=[f['sample_id'] for f in load(V/'frames.json')['frames']]
    from experiments.c0500_ray_v1.data import Dataset
    te=Dataset('GFIE','official',VARIANTS['R5'],'test',labels=False);us=te.usable_indices()
    rnd=[te.rows[i]['sample_id'] for i in np.random.default_rng(1).choice(us,200,replace=False)]
    trn=[r['sample_id'] for r in R if r['split']=='train'];trn=[trn[i] for i in np.random.default_rng(2).choice(len(trn),500,replace=False)]
    args=[(by[s],'vis') for s in vis]+[(by[s],'test') for s in rnd]+[(by[s],'train') for s in trn]
    t=time.time()
    with Pool(npr) as p:res=p.map(one,args,chunksize=1)
    wall=time.time()-t;summ={}
    for sp in ['test','train']:
        ok=[x for x in res if x['split']==sp and 'error' not in x];f=lambda g:[v for v in map(g,ok) if v is not None]
        s=dict(frames=len(ok),errors=sum(1 for x in res if x['split']==sp and 'error' in x),
            old=dict(gt_occluded=float(np.mean(f(lambda x:x['old_gt_occluded']))),removed_5cm=float(np.mean(f(lambda x:x['old_removed_5cm']))),removed_10cm=float(np.mean(f(lambda x:x['old_removed_10cm']))),
                nearest_mean=float(np.mean(f(lambda x:x['R5']['nearest']))),nearest_median=float(np.median(f(lambda x:x['R5']['nearest']))),
                le5=float(np.mean([x['R5']['nearest']<=5 for x in ok])),le10=float(np.mean([x['R5']['nearest']<=10 for x in ok])),n=float(np.mean(f(lambda x:x['R5']['n']))),supported=float(np.mean(f(lambda x:x['R5']['supported']))),near_eye_50cm=float(np.mean(f(lambda x:x['R5']['near_eye_50cm'])))))
        for k in ['k1','k1.5']:
            g=lambda q:f(lambda x:x[k].get(q));nr=g('nearest')
            s[k]={q:float(np.mean(g(q))) for q in ['gt_occluded_2cm','gt_occluded_5cm','removed_5cm','removed_10cm','n','rays','hits','render_s','ray_s','near_eye_50cm']+(['flag_old','flag_rank1','flag_m05','flag_dense','flag_any','sparse_cone','blind'] if k=='k1' else [])}
            s[k].update(nearest_mean=float(np.mean(nr)),nearest_median=float(np.median(nr)),le5=float(np.mean(np.array(nr)<=5)),le10=float(np.mean(np.array(nr)<=10)),
                frames_lt400=int(sum(x<400 for x in g('n'))),gt_gap_median=float(np.median(g('gt_zbuf_gap_cm'))))
        summ[sp]=s
    summ['wall_s']=wall;summ['nproc']=npr;summ['cloud_full_mean']=float(np.mean([x['cloud_full'] for x in res if 'error' not in x]))
    write(V/'zbuf_smoke.json',dict(doc=__doc__,summary=summ,frames=res,utc=now()));print(json.dumps(summ,indent=1))
    for x in res:
        if 'error' in x:print(x['sample_id'],x['error']);break
if __name__=='__main__':main(int(sys.argv[1]))
