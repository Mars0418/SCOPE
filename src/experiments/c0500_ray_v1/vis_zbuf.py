"""2026-11-03 z-buffer visualisation for the 8 vis_batch2 frames (no labels used for rendering; GT only drawn as a marker).
Per frame: (1) simulated first-person view: ALL valid full-resolution Kinect depth pixels (no subsampling, no visibility filter; only the
15 cm head zero), RGB-coloured, splatted (radius 1.5*z/fx) into a pinhole camera at the dataset eye looking along d0 (110 deg horizontal
FOV, 1280x960), nearest-surface z-buffer; black = no surface. Clean + overlay (d0 cross, GT, R5z/R5 candidates).
(2) the angular z-buffer R5z actually uses (k=1, 0.1 deg/px, azimuthal-equidistant around d0, 90 deg rings), distance colour-coded.
(3) 100k-point random subsample of the full-res cloud (unfiltered), int16 mm + uint8 RGB, for the interactive page.
Writes OUT/vis_zbuf/."""
import json,numpy as np,cv2
from experiments.c0500_ray_v1.common import *
from experiments.c0500_ray_v1 import gfie,candidates as cand
from experiments.c0500_ray_v1.zbuf_smoke import render,rays_pix,mapcoords,NP,RES,TH
from experiments.c0500_ray_v1.common import BUDGET
from experiments.gfie_c0400_v1 import common as gf
O=OUT/'vis_zbuf';BASE=OUT/'inputs/GFIE/official'
W,H=1280,960;F=(W/2)/np.tan(np.deg2rad(55))
def full_rgb(row):
    D=gfie.depth_raster(row);img=cv2.imread(row['rgb']);assert img.shape[:2]==D.shape,(img.shape,D.shape)
    vv,uu=np.nonzero(D>0);z=D[vv,uu];P=np.stack([(uu+.5-gf.CX)/gf.FX*z,(vv+.5-gf.CY)/gf.FY*z,z],-1);return P,img[vv,uu],D
def cam(d):
    f=d/np.linalg.norm(d);r=np.cross([0,1,0],f);r/=np.linalg.norm(r);return f,r,np.cross(f,r)
def proj(Q,E,f,r,dn):
    v=np.atleast_2d(Q)-E;zc=v@f;return np.stack([F*(v@r)/zc+W/2,F*(v@dn)/zc+H/2],-1),zc
def fpv(P,C,E,f,r,dn):
    uv,zc=proj(P,E,f,r,dn);ok=zc>5;uv,zc,C,Pz=uv[ok],zc[ok],C[ok],P[ok,2]
    R=np.clip(1.5*Pz/gf.FX*F/zc,.5,8);iu=np.round(uv[:,0]).astype(int);iv=np.round(uv[:,1]).astype(int);Ri=np.ceil(R).astype(int)
    K=[];Z=[];I=[]
    for Rr in np.unique(Ri):
        s=np.flatnonzero(Ri==Rr)
        for dx in range(-Rr,Rr+1):
            for dy in range(-Rr,Rr+1):
                m=s[dx*dx+dy*dy<=R[s]**2+.25];x=iu[m]+dx;y=iv[m]+dy;g=(x>=0)&(x<W)&(y>=0)&(y<H);K.append(y[g]*W+x[g]);Z.append(zc[m[g]]);I.append(m[g])
    K=np.concatenate(K);Z=np.concatenate(Z);I=np.concatenate(I);o=np.lexsort((Z,K));K,I=K[o],I[o];fst=np.r_[True,K[1:]!=K[:-1]]
    out=np.zeros((H*W,3),np.uint8);out[K[fst]]=C[I[fst]];return out.reshape(H,W,3)
def r5z(zi,tt,P,lo,hi,sid,b):
    chosen=[];seen=set()
    for pix in rays_pix(sid,*b):
        for q in zi[pix]:
            if q>=0 and lo<=tt[q]<=hi and q not in seen:seen.add(q);chosen.append(q)
            if len(chosen)>=BUDGET:break
        if len(chosen)>=BUDGET:break
    return P[np.array(chosen,int)]
def pick_extra():
    X=[x for x in load(OUT/'vis_batch2/zbuf_smoke.json')['frames'] if x['split']=='test' and 'error' not in x]
    a=max([x for x in X if x['k1']['gt_occluded_5cm']],key=lambda x:x['k1']['removed_5cm'] or 0)
    b=max([x for x in X if x['sample_id']!=a['sample_id']],key=lambda x:x['k1']['near_eye_50cm'] or 0)
    return [(a['sample_id'],'extra: GT judged occluded by z-buffer (5 cm tol)'),(b['sample_id'],'extra: most R5z candidates on own body (<50 cm from eye)')]
def main():
    fr={f['sample_id']:f for f in load(OUT/'vis_batch2/frames.json')['frames']}
    todo=[(s,fr[s]['reason']) for s in fr]+pick_extra()
    by={r['sample_id']:r for r in gfie.rows()};O.mkdir(parents=True,exist_ok=True);meta=[]
    for i,(sid,why) in enumerate(todo):
        row=by[sid];E=np.asarray(row['eye_cm'],float);T=np.asarray(row['target_cm'],float)
        with np.load(BASE/'cache'/key(sid)) as z:d0=z['direction_world'].astype(float);lo,hi=z['distance_interval_m'];r5=z['points_ray'][z['mask_ray']].astype(float)
        P,C,D=full_rgb(row);t=np.linalg.norm(P-E,axis=1);keep=t>15;Pk,Ck=P[keep],C[keep]
        b=cand._basis(d0);zd,zi,tt,own,rw=render(Pk,E,*b,1.);z5=r5z(zi,tt,Pk,lo,hi,sid,b)
        vis=(own>=0)&(tt<=zd[np.maximum(own,0)]+1.+2*rw);flag=np.full(len(P),2,np.uint8);fk=np.where(own>=0,np.where(vis,0,1),3).astype(np.uint8);flag[keep]=fk
        tT,_,pxT,pyT=mapcoords((T-E)[None],*b);pT=int(np.clip(round(pyT[0]),0,NP-1)*NP+np.clip(round(pxT[0]),0,NP-1));gap=float(tT[0]-zd[pT]);gocc=gap>2.
        f,r,dn=cam(d0);img=fpv(Pk,Ck,E,f,r,dn);cv2.imwrite(str(O/f'{i}_fpv.jpg'),img,[cv2.IMWRITE_JPEG_QUALITY,85])
        ov=img.copy()
        for Q,col,rad in [(r5,(255,160,40),3),(z5,(40,40,255),3)]:
            uv,zc=proj(Q,E,f,r,dn)
            for (u,v),zz in zip(uv,zc):
                if zz>0 and 0<=u<W and 0<=v<H:cv2.circle(ov,(int(u),int(v)),rad,col,-1,cv2.LINE_AA)
        cv2.drawMarker(ov,(W//2,H//2),(255,255,255),cv2.MARKER_CROSS,40,2,cv2.LINE_AA)
        uv,gz=proj(T,E,f,r,dn)
        if gz[0]>0:
            gu,gv=uv[0];c=(40,40,255) if gocc else (60,255,60);cv2.circle(ov,(int(gu),int(gv)),16,(0,0,0),6,cv2.LINE_AA);cv2.circle(ov,(int(gu),int(gv)),16,c,3,cv2.LINE_AA)
            if gocc:cv2.drawMarker(ov,(int(gu),int(gv)),c,cv2.MARKER_TILTED_CROSS,22,3,cv2.LINE_AA)
        cv2.imwrite(str(O/f'{i}_fpv_overlay.jpg'),ov,[cv2.IMWRITE_JPEG_QUALITY,85])
        Z=zd.reshape(NP,NP);hit=np.isfinite(Z);Zc=np.where(hit,Z,0)
        zlo,zhi=np.percentile(Z[hit],[2,98]);col=cv2.applyColorMap(np.clip((Zc-zlo)/(zhi-zlo)*255,0,255).astype(np.uint8),cv2.COLORMAP_TURBO);col[~hit]=0
        col=cv2.resize(col,(900,900),interpolation=cv2.INTER_AREA);s9=900/NP
        for a in [30,60,90]:cv2.circle(col,(450,450),int(a/TH*450),(255,255,255),1,cv2.LINE_AA)
        cv2.drawMarker(col,(450,450),(255,255,255),cv2.MARKER_CROSS,24,2)
        _,_,qx,qy=mapcoords(z5-E,*b)
        for x,y in zip(qx,qy):cv2.circle(col,(int(x*s9),int(y*s9)),2,(255,255,255),-1)
        c=(40,40,255) if gocc else (60,255,60);cv2.circle(col,(int(pxT[0]*s9),int(pyT[0]*s9)),10,c,2,cv2.LINE_AA)
        cv2.imwrite(str(O/f'{i}_zbuf.jpg'),col,[cv2.IMWRITE_JPEG_QUALITY,85])
        sub=np.random.default_rng(0).choice(len(P),min(100000,len(P)),replace=False)
        np.concatenate([np.round(P[sub]*10).astype('<i2').view(np.uint8).reshape(-1,6),C[sub][:,::-1],flag[sub][:,None]],1).astype(np.uint8).tofile(O/f'{i}_cloud.bin')
        meta.append(dict(i=i,sample_id=sid,reason=why,eye=E.tolist(),target=T.tolist(),d0=(d0/np.linalg.norm(d0)).tolist(),gt_dist=float(np.linalg.norm(T-E)),
            n_full=int(len(P)),n_render=int(keep.sum()),n_sub=int(len(sub)),zbuf_range_cm=[float(zlo),float(zhi)],interval_cm=[float(lo),float(hi)],
            gt_zbuf_gap_cm=gap,gt_occluded_2cm=bool(gocc),occluded_fraction_full=float((fk==1).mean()),
            r5z=np.round(z5,1).tolist(),r5=np.round(r5,1).tolist(),r5z_nearest=float(np.linalg.norm(z5-T,axis=1).min()),r5_nearest=float(np.linalg.norm(r5-T,axis=1).min()),
            r5z_near_eye_50cm=float((np.linalg.norm(z5-E,axis=1)<50).mean())))
        print(sid,why,len(P),round(gap,2),flush=True)
    write(O/'meta.json',dict(frames=meta,doc=__doc__,utc=now()))
if __name__=='__main__':main()
