"""Batch-2 item 4 (2026-11-02): candidate-selection visualisation on GFIE test frames, original GaT directions (GFIE, not GFIEft),
so the existing R0 / R5 seed42 checkpoints apply. R0 = WSE400 all-surface (cache points_all); R2 = WSE400 on the first-visible pool,
recomputed here (same rule as prepare_visible.py, no checkpoint); R5 = ray sampling + first-visible + 15 cm head zero + self-attn
(cache points_ray). Models run on CPU, best_3d checkpoints. Read-only w.r.t. runs; writes OUT/vis_batch2/.
python -m experiments.c0500_ray_v1.vis_batch2 stats NPROC | build"""
import sys,json,base64
import numpy as np,cv2
from .common import *
from . import gfie,candidates as cand
from experiments.gfie_c0400_v1 import common as gf
V=OUT/'vis_batch2'

def cloud_of(row):
    D=gfie.depth_raster(row);vv,uu=np.mgrid[3:gf.H0:6,3:gf.W0:6];z=D[vv,uu];m=z>0
    return np.stack([(uu[m]+.5-gf.CX)/gf.FX*z[m],(vv[m]+.5-gf.CY)/gf.FY*z[m],z[m]],-1).astype(np.float32)
def occluder(cloud,eye,T,S):
    """First-visible test of the GT itself: 3rd-nearest surface distance in the 1 deg cone around E->T, and the spread of the
    nearest surface depth within a 3 deg cone (depth discontinuity = occlusion edge)."""
    v=cloud.astype(float)-eye;t=np.linalg.norm(v,axis=1);u=v/t[:,None];g=(T-eye)/np.linalg.norm(T-eye)
    ang=np.degrees(np.arccos(np.clip(u@g,-1,1)));tg=float(np.linalg.norm(T-eye))
    c1=np.sort(t[ang<=1.]);occ=float(c1[min(3,len(c1))-1]) if len(c1) else None
    c3=t[ang<=3.];edge=float((np.percentile(c3,90)-np.percentile(c3,10))/S) if len(c3)>5 else None
    return dict(gt_dist=tg,occluder=occ,gt_hidden=bool(occ is not None and tg>occ+.02*S),depth_spread_3deg_S=edge)
def r2_of(row,c,cloud):
    eye=np.asarray(row['eye_cm'],float);S=float(np.linalg.norm(eye));interval=c['distance_interval_m']
    ids=cand.in_interval(cloud,eye,interval);vis,_=cand.visible_ids(cloud,eye,S,ids)
    pts,src,_=cand.select(cloud,vis,eye,c['direction_world'].astype(float),interval,S,row['sample_id'])
    vset=np.zeros(len(cloud),bool);vset[vis]=True
    lut={tuple(q):j for j,q in enumerate(cloud.tolist())};s0=np.array([lut.get(tuple(q),-1) for q in c['points_all'].tolist()])
    kept0=np.array([j>=0 and vset[j] for j in s0])
    return pts,kept0,dict(pool_all=int(len(ids)),pool_visible=int(len(vis)),pool_removed_fraction=float(1-len(vis)/max(1,len(ids))),r0_removed_fraction=float(1-kept0.mean()))
def one_stats(row):
    try:
        c=dict(np.load(gfie.CACHE/key(row['sample_id'])));cloud=cloud_of(row);eye=np.asarray(row['eye_cm'],float);T=np.asarray(row['target_cm'],float)
        pts,kept0,st=r2_of(row,c,cloud);st.update(occluder(cloud,eye,T,float(np.linalg.norm(eye))))
        st['nearest_r0']=float(np.linalg.norm(c['points_all'][c['mask_all']]-T,axis=1).min());st['nearest_r2']=float(np.linalg.norm(pts-T,axis=1).min())
        return dict(sample_id=row['sample_id'],**st)
    except Exception as e:return dict(sample_id=row['sample_id'],error=repr(e)[:200])
def stats(npr):
    from multiprocessing import Pool
    R=[r for r in gfie.rows() if r['split']=='test'];rng=np.random.default_rng(0);pick=[R[i] for i in sorted(rng.choice(len(R),800,replace=False))]
    with Pool(npr) as p:out=p.map(one_stats,pick,chunksize=4)
    V.mkdir(parents=True,exist_ok=True);write(V/'frame_stats.json',out);print('stats',len(out),sum('error' in o for o in out))
def preds(variant):
    return {json.loads(l)['sample_id']:json.loads(l) for l in open(OUT/f'runs/GFIE/official/{variant}/seed42/evaluation_best_3d/predictions_global_mean.jsonl')}
def choose():
    S={s['sample_id']:s for s in load(V/'frame_stats.json') if 'error' not in s};P0,P5=preds('R0'),preds('R5')
    ok=[s for s in S if s in P0 and s in P5 and P0[s]['status']=='predicted' and P5[s]['status']=='predicted']
    ini=lambda s:P0[s]['initial_angle_deg'];sc=lambda s:s.split('/')[1];used=set();out=[]
    def take(cands,key,n,why):
        for s in sorted(cands,key=key):
            if len([o for o in out if o[1]==why])>=n:break
            if s in used or sc(s) in {sc(o[0]) for o in out}:continue
            used.add(s);out.append((s,why))
    take([s for s in ok if ini(s)<10],lambda s:abs(ini(s)-5),2,'good d0 (<10°)')
    take([s for s in ok if ini(s)>20],lambda s:abs(ini(s)-30),2,'bad d0 (>20°)')
    take([s for s in ok if 10<=ini(s)<=25],lambda s:-S[s]['r0_removed_fraction'],2,'first-visible removes many R0 candidates')
    take([s for s in ok if S[s]['gt_hidden'] or (S[s]['depth_spread_3deg_S'] or 0)>.3],lambda s:-(S[s]['nearest_r2']-S[s]['nearest_r0']),2,'GT near occlusion edge / hidden by filter')
    return out,S
def project(P):
    P=np.asarray(P,float);return np.stack([P[:,0]/P[:,2]*gf.FX+gf.CX-.5,P[:,1]/P[:,2]*gf.FY+gf.CY-.5],-1)
def angle(a,b):return float(np.degrees(np.arccos(np.clip(np.dot(a,b)/np.linalg.norm(a)/np.linalg.norm(b),-1,1))))
def build():
    import torch
    from cvgte.uniform_decode import decode_prediction
    from .data import Dataset
    from .train import build as mk
    torch.set_num_threads(8);chosen,S=choose();models={}
    for v in ['R0','R5']:
        m,_=mk(VARIANTS[v],42);m.load_state_dict(torch.load(OUT/f'runs/GFIE/official/{v}/seed42/best_3d.pt',map_location='cpu',weights_only=False)['state_dict']);models[v]=m.eval()
    data={v:Dataset('GFIE','official',VARIANTS[v],'test',labels=False) for v in ['R0','R5']};index={r['sample_id']:i for i,r in enumerate(data['R0'].rows)}
    frames=[]
    for sid,why in chosen:
        row=data['R0'].rows[index[sid]];c=dict(np.load(gfie.CACHE/key(sid)));cloud=cloud_of(row)
        eye=np.asarray(row['eye_cm'],float);T=np.asarray(row['target_cm'],float);d0=c['direction_world'].astype(float);d0/=np.linalg.norm(d0)
        r2pts,kept0,_=r2_of(row,c,cloud)
        sub=cloud[np.random.default_rng(0).choice(len(cloud),min(7000,len(cloud)),replace=False)]
        img=cv2.imread(row['rgb']);H,W=img.shape[:2];sc=640/W;img=cv2.resize(img,(640,int(H*sc)),interpolation=cv2.INTER_AREA)
        ok,buf=cv2.imencode('.jpg',img,[cv2.IMWRITE_JPEG_QUALITY,78])
        f=dict(sample_id=sid,reason=why,eye=eye.tolist(),target=T.tolist(),d0_end=(eye+d0*np.linalg.norm(T-eye)*1.3).tolist(),
            initial_angle=angle(d0,T-eye),image='data:image/jpeg;base64,'+base64.b64encode(buf).decode(),img_scale=sc,img_w=640,img_h=img.shape[0],
            cloud=np.round(sub,1).tolist(),gt_uv=(project(T[None])[0]*sc).tolist(),eye_uv=(project(eye[None])[0]*sc).tolist(),
            d0_uv=(project((eye+d0*np.linalg.norm(T-eye))[None])[0]*sc).tolist(),stats=S[sid],methods={})
        for v in ['R0','R5']:
            with torch.inference_mode():
                x,_,_=data[v].batch([index[sid]],'cpu');p=models[v](x)
                dec={m:decode_prediction(p,x,m)['gaze_xyz_m'][0].numpy().astype(float) for m in ['global_mean','argmax']}
            mk_=x['query_mask'][0].numpy();pts=x['query_xyz_m'][0].numpy()[mk_];pr=p['probabilities'][0].numpy()[mk_]
            f['methods'][v]=dict(points=np.round(pts,1).tolist(),prob=pr.tolist(),uv=np.round(project(pts)*sc,1).tolist(),n=int(len(pts)),
                nearest=float(np.linalg.norm(pts-T,axis=1).min()),
                out={m:dict(xyz=z.tolist(),uv=(project(z[None])[0]*sc).tolist(),err3d=float(np.linalg.norm(z-T)),angle=angle(z-eye,T-eye)) for m,z in dec.items()})
        rem=c['points_all'][c['mask_all']&~kept0]
        f['methods']['R2']=dict(points=np.round(r2pts,1).tolist(),uv=np.round(project(r2pts)*sc,1).tolist(),n=int(len(r2pts)),nearest=float(np.linalg.norm(r2pts-T,axis=1).min()),
            removed=np.round(rem,1).tolist(),removed_uv=np.round(project(rem)*sc,1).tolist(),n_removed=int(len(rem)),n_r0=int(c['mask_all'].sum()))
        frames.append(f);print(sid,why,round(f['initial_angle'],1),{v:round(f['methods'][v]['out']['global_mean']['angle'],1) for v in ['R0','R5']},flush=True)
    write(V/'frames.json',dict(frames=frames,utc=now(),note='GFIE test, original GaT d0; R0/R5 seed42 best_3d; R2 candidates only (no checkpoint)'))
if __name__=='__main__':
    if sys.argv[1]=='stats':stats(int(sys.argv[2]))
    else:build()
