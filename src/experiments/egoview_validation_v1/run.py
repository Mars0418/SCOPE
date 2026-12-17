"""Zero-training checks for the eye-view framework (V0/V1/V2). Read-only on all inputs.
V0: first-hit of rays from the eye on current six-view Pi3X points (native maps); oracle GT direction.
V1: fused GaT direction with GT radial distance (direction-only error).
V2: render eye-centred virtual views (RGB+depth+xyz) for every test sample; review sheet for 52.
Each sample is processed in the fold where it is the held-out test sample (training-only r0)."""
import os,sys,json,math,time,hashlib
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from multiprocessing import Pool
from cvgte import factorial_inputs as fi, factorial_train as ft
from cvgte.training import read_jsonl
ROOT=fi.ROOT; OUT=ROOT/'outputs/egoview_validation_v1'; RV=OUT/'renders'
DMIN=15.0      # cm: skip own head/face
ALPHA=math.radians(0.75); K_SUPPORT=3; BAND=3.0
W,H,FOVH=320,240,100.0
F=(W/2)/math.tan(math.radians(FOVH/2))
LAB={r['sample_id']:r for r in read_jsonl(ft.ds.V2/'evaluation_only.jsonl')}

def pt(d):
    return np.array(d['xyz_m'],float) if d and d.get('valid') else None

def load_cloud(row):
    name=row['sample_id'].replace('/','__')+'.npz'; p=ROOT/'outputs/uniform_gt_decode_v1/native_geometry'/row['scene']/name
    if not p.exists(): p=fi.OUT/'native_bounds'/name   # same fallback as factorial_inputs.NativeBounds
    if not p.exists(): return raster_cloud(row)
    n=np.load(p)
    P=n['points'];V=n['valid']; cols=[];pts=[];spacing=[]
    for v,view in enumerate(row['views']):
        im=Image.open(view['image']);im.draft('RGB',(448*2,336*2));im=np.asarray(im.convert('RGB').resize((448,336),Image.BILINEAR))
        m=V[v]; p=P[v][m]; pts.append(p); cols.append(im[m])
        RT=np.array(view['RT'],float); C=-RT[:,:3].T@RT[:,3]
        fx=float(view['K'][0][0]); spacing.append(np.linalg.norm(p-C,axis=1)*(view['width']/448)/fx)
    return np.concatenate(pts).astype(np.float64),np.concatenate(cols),np.concatenate(spacing)

def raster_cloud(row):
    """Fallback: back-project the cached six-view Pi3X depth raster (used by the current model)."""
    z=np.load(row['cache_path']); D=z['depth_m'];M=z['depth_valid'];K=z['K'];RT=z['RT']; h,w=D.shape[1:]
    vv,uu=np.mgrid[0:h,0:w]; pix=np.stack([uu+.5,vv+.5,np.ones_like(uu)],-1).reshape(-1,3).astype(np.float64)
    pts=[];cols=[];spacing=[]
    for v,view in enumerate(row['views']):
        m=M[v].reshape(-1); d=D[v].reshape(-1)[m].astype(np.float64)
        Xc=(pix[m]@np.linalg.inv(K[v]).T)*d[:,None]; R=RT[v][:,:3].astype(np.float64);t=RT[v][:,3].astype(np.float64)
        pts.append((Xc-t)@R); spacing.append(d/float(K[v][0,0]))
        im=Image.open(view['image']);im.draft('RGB',(w*2,h*2));im=np.asarray(im.convert('RGB').resize((w,h),Image.BILINEAR)).reshape(-1,3)
        cols.append(im[m])
    return np.concatenate(pts),np.concatenate(cols),np.concatenate(spacing)

def world_up(row):
    ys=[np.array(v['RT'],float)[1,:3] for v in row['views']]  # camera +y (down) in world
    u=-np.mean(ys,0); return u/np.linalg.norm(u)

def first_hit(E,d,P):
    v=P-E; t=v@d; ok=t>DMIN
    if not ok.any(): return None
    perp=np.linalg.norm(v[ok]-np.outer(t[ok],d),axis=1); m=perp<np.tan(ALPHA)*t[ok]
    ts=np.sort(t[ok][m])
    for i in range(len(ts)-K_SUPPORT+1):
        if ts[i+K_SUPPORT-1]-ts[i]<=BAND: return float(ts[i])
    return None

def basis(a,up):
    z=a/np.linalg.norm(a); x=np.cross(-up,z); 
    if np.linalg.norm(x)<1e-6: x=np.cross(np.array([1.,0,0]),z)
    x/=np.linalg.norm(x); y=np.cross(z,x); return x,y,z

def project(E,B,X):
    x,y,z=B; v=np.atleast_2d(X)-E; zc=v@z
    return np.stack([F*(v@x)/zc+W/2,F*(v@y)/zc+H/2],1),zc

def render(E,B,P,C,S):
    uv,zc=project(E,B,P); ok=(zc>DMIN)&np.isfinite(uv).all(1)
    uv,zc,C,S,P=uv[ok],zc[ok],C[ok],S[ok],P[ok]
    rad=np.clip(np.round(F*S/zc/2),0,3).astype(int)
    u=np.round(uv[:,0]).astype(int);v=np.round(uv[:,1]).astype(int)
    rgb=np.zeros((H,W,3),np.uint8);dep=np.full((H,W),np.inf,np.float32);xyz=np.zeros((H,W,3),np.float32)
    order=np.argsort(-zc)
    for r in range(3,-1,-1):
        for dx in range(-r,r+1):
            for dy in range(-r,r+1):
                if max(abs(dx),abs(dy))!=r: continue
                sel=order[rad[order]>=r]; uu=u[sel]+dx;vv=v[sel]+dy
                m=(uu>=0)&(uu<W)&(vv>=0)&(vv<H); sel,uu,vv=sel[m],uu[m],vv[m]
                closer=zc[sel]<dep[vv,uu]; sel,uu,vv=sel[closer],uu[closer],vv[closer]
                rgb[vv,uu]=C[sel];dep[vv,uu]=zc[sel];xyz[vv,uu]=P[sel]
    return rgb,dep,xyz

def process(job):
    try: return _process(job)
    except Exception as e:
        import traceback; return dict(sample_id=job[1]['sample_id'],fold=job[0],has_T=False,has_Eg=False,error=repr(e),trace=traceback.format_exc()[-800:],view_fill=0.0)

def _process(job):
    fold,row=job; sid=row['sample_id']; lab=LAB.get(sid,{})
    T=pt(lab.get('target_3d'));Eg=pt(lab.get('eye_3d'))
    c=fi.cached(fold,sid); E=np.array(c['eye_xyz'],float); g=np.array(c['direction_world'],float); g/=np.linalg.norm(g)
    P,Cc,S=load_cloud(row); rec=dict(sample_id=sid,fold=fold,has_T=T is not None,has_Eg=Eg is not None,n_points=int(len(P)),cloud_source='raster' if not ((ROOT/'outputs/uniform_gt_decode_v1/native_geometry'/row['scene']/(sid.replace('/','__')+'.npz')).exists() or (fi.OUT/'native_bounds'/(sid.replace('/','__')+'.npz')).exists()) else 'native')
    if T is not None:
        rec['T_nearest_surface_cm']=float(np.min(np.linalg.norm(P-T,axis=1)))
        for name,eye in [('Eg',Eg),('Ehb',E)]:
            if eye is None: continue
            dT=T-eye; r=np.linalg.norm(dT); dg=dT/r; rec[f'r_{name}']=float(r)
            t=first_hit(eye,dg,P)                                   # V0 oracle direction
            rec[f'V0_{name}_hit']=t is not None
            if t is not None: rec[f'V0_{name}_err']=float(np.linalg.norm(eye+t*dg-T)); rec[f'V0_{name}_radial']=float(t-r)
            rec[f'V1_{name}_err']=float(np.linalg.norm(eye+r*g-T))  # V1 direction only
            rec[f'ang_{name}_deg']=float(np.degrees(np.arccos(np.clip(g@dg,-1,1))))
        t=first_hit(E,g,P); rec['FH_Ehb_hit']=t is not None          # E1-like zero-training baseline
        if t is not None: rec['FH_Ehb_err']=float(np.linalg.norm(E+t*g-T))
    B=basis(g,world_up(row)); rgb,dep,xyz=render(E,B,P,Cc,S)
    if T is not None:
        uvT,zT=project(E,B,T); rec['T_uv']=uvT[0].tolist(); rec['T_in_view']=bool(zT[0]>0 and 0<=uvT[0][0]<W and 0<=uvT[0][1]<H)
        if rec['T_in_view']:
            u,v=int(uvT[0][0]),int(uvT[0][1]); rec['T_pixel_depth_err']=float(dep[v,u]-zT[0]) if np.isfinite(dep[v,u]) else None
    rec['view_fill']=float(np.isfinite(dep).mean())
    name=sid.replace('/','__'); RV.mkdir(parents=True,exist_ok=True)
    Image.fromarray(rgb).save(RV/(name+'.png'))
    np.savez_compressed(RV/(name+'.npz'),depth=dep.astype(np.float16),xyz=xyz.astype(np.float16),eye=E,basis=np.stack(B),f=F)
    return rec

def jobs():
    out=[]
    for f in fi.FOLDS:
        for r in ft.ds.rows_for(f):
            if r['split']=='test': out.append((f,r))
    return out

def summarize(recs):
    import collections
    def stats(a):
        a=np.array([x for x in a if x is not None],float)
        return dict(n=len(a),mean=float(a.mean()) if len(a) else None,median=float(np.median(a)) if len(a) else None,p75=float(np.percentile(a,75)) if len(a) else None)
    out={};keys=['V0_Eg_err','V0_Ehb_err','V1_Eg_err','V1_Ehb_err','FH_Ehb_err','ang_Ehb_deg','T_nearest_surface_cm','V0_Eg_radial','V0_Ehb_radial']
    by=collections.defaultdict(list)
    for r in recs: by[r['fold']].append(r)
    for f,rs in by.items():
        out[f]={k:stats([r.get(k) for r in rs]) for k in keys}
        rt=[r for r in rs if r['has_T']]
        out[f]['V0_Eg_hit_rate']=float(np.mean([r.get('V0_Eg_hit',False) for r in rt if r['has_Eg']]))
        out[f]['V0_Ehb_hit_rate']=float(np.mean([r.get('V0_Ehb_hit',False) for r in rt]))
        out[f]['FH_hit_rate']=float(np.mean([r.get('FH_Ehb_hit',False) for r in rt]))
        out[f]['V0_Eg_within_10cm']=float(np.mean([r.get('V0_Eg_err',1e9)<10 for r in rt if r['has_Eg']]))
        out[f]['V0_Eg_within_25cm']=float(np.mean([r.get('V0_Eg_err',1e9)<25 for r in rt if r['has_Eg']]))
        out[f]['T_in_view_rate']=float(np.mean([r.get('T_in_view',False) for r in rt]))
        out[f]['view_fill']=float(np.mean([r['view_fill'] for r in rs]))
    macro={k:float(np.mean([out[f][k]['mean'] for f in out if out[f][k]['mean'] is not None])) for k in keys}
    macro.update({k:float(np.mean([out[f][k] for f in out])) for k in ['V0_Eg_hit_rate','V0_Ehb_hit_rate','FH_hit_rate','V0_Eg_within_10cm','V0_Eg_within_25cm','T_in_view_rate','view_fill']})
    out['macro_equal_scene']=macro; return out

def sheet(recs,n_per=13):
    rng=np.random.default_rng(0); pick=[]
    for f in fi.FOLDS:
        rs=[r for r in recs if r['fold']==f and r['has_T']]; pick+= [rs[i] for i in rng.choice(len(rs),min(n_per,len(rs)),replace=False)]
    tiles=[]
    for r in pick:
        name=r['sample_id'].replace('/','__'); im=Image.open(RV/(name+'.png')).convert('RGB')
        z=np.load(RV/(name+'.npz')); d=z['depth'].astype(float); fin=np.isfinite(d)
        dm=np.zeros(d.shape);
        if fin.any(): lo,hi=np.percentile(d[fin],[2,98]); dm[fin]=1-np.clip((d[fin]-lo)/max(hi-lo,1e-6),0,1)
        dimg=Image.fromarray((np.stack([dm*255,dm*180,dm*60],-1)).astype(np.uint8))
        for img in (im,dimg):
            dr=ImageDraw.Draw(img); dr.line([(W/2-6,H/2),(W/2+6,H/2)],fill=(255,255,255));dr.line([(W/2,H/2-6),(W/2,H/2+6)],fill=(255,255,255))
            if r.get('T_in_view'): u,v=r['T_uv']; dr.ellipse([u-6,v-6,u+6,v+6],outline=(0,255,0),width=2)
        tile=Image.new('RGB',(2*W,H+28),(20,20,20)); tile.paste(im,(0,28)); tile.paste(dimg,(W,28))
        txt=f"{r['sample_id']}  ang={r.get('ang_Ehb_deg',float('nan')):.1f}deg  V0(GT dir)={r.get('V0_Eg_err',float('nan')):.0f}cm  surfdist={r.get('T_nearest_surface_cm',float('nan')):.0f}cm"
        ImageDraw.Draw(tile).text((4,6),txt,fill=(230,230,230)); tiles.append(tile)
    cols=2; rows=math.ceil(len(tiles)/cols); S=Image.new('RGB',(cols*2*W,rows*(H+28)),(0,0,0))
    for i,t in enumerate(tiles): S.paste(t,((i%cols)*2*W,(i//cols)*(H+28)))
    S.save(OUT/'review_sheet.jpg',quality=88)
    for k in range(0,len(tiles),8):
        part=Image.new('RGB',(cols*2*W,4*(H+28)),(0,0,0))
        for i,t in enumerate(tiles[k:k+8]): part.paste(t,((i%cols)*2*W,(i//cols)*(H+28)))
        part.save(OUT/f'review_part{k//8+1}.jpg',quality=88)
    json.dump([r['sample_id'] for r in pick],open(OUT/'review_ids.json','w'))

if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True); js=jobs()
    if len(sys.argv)>1 and sys.argv[1]=='smoke': js=js[:3]
    t0=time.time()
    with Pool(int(os.environ.get('NPROC','8'))) as p: recs=p.map(process,js,chunksize=4)
    with open(OUT/'per_sample.jsonl','w') as f:
        for r in recs: f.write(json.dumps(r)+'\n')
    s=summarize(recs); s['params']=dict(DMIN_cm=DMIN,alpha_deg=math.degrees(ALPHA),k_support=K_SUPPORT,band_cm=BAND,view=dict(W=W,H=H,fov_h_deg=FOVH,axis='fused GaT direction',origin='head-box eye'),seconds=time.time()-t0)
    json.dump(s,open(OUT/'summary.json','w'),indent=1); sheet(recs)
    print(json.dumps(s['macro_equal_scene'],indent=1))
