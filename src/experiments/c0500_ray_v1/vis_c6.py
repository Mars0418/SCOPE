"""Export C0600 region partitions for a few validation cases (after a short warm-up, same as diag_c6; nothing saved to runs/).
Writes outputs/c0500_ray_v1/vis_c6/cases.json with candidate points (cm), hard region id, region centroids/probabilities,
eye, target, initial/round-1/round-2 rays. python -m experiments.c0500_ray_v1.vis_c6 --warm 1000"""
import argparse,json
import numpy as np,torch
from .common import *
from .data import Dataset
from .train import build,c6_loss
def warm(ds_name,fold,steps):
    spec=VARIANTS['C0600'];m,_=build(spec,42);m.cuda();tr=Dataset(ds_name,fold,spec,'train')
    idx=np.random.default_rng(0).permutation(tr.usable_indices());opt=torch.optim.Adam(m.parameters(),lr=1e-4)
    loss=c6_loss(1. if ds_name=='MVGT' else 0.);step=0
    while step<steps:
        for s in range(0,len(idx),8):
            x,y,_=tr.batch(idx[s:s+8],'cuda');v,_=loss(m(x),y,x,tr.spec['direction_weight']);opt.zero_grad();v.backward();opt.step();step+=1
            if step>=steps:break
    return m,spec
def color(k):
    import colorsys;h=(k*137.508)%360/360.;r,g,b=colorsys.hls_to_rgb(h,.52 if k%2 else .42,.62);return int(b*255),int(g*255),int(r*255)
def overlay(img,uv,regs,top,tuv,scale):
    import cv2
    for (u,v),k in zip(uv,regs):
        if 0<=u<img.shape[1] and 0<=v<img.shape[0]:cv2.circle(img,(int(u),int(v)),max(2,int(4*scale)) if k==top else max(1,int(2.5*scale)),color(k),-1,cv2.LINE_AA)
    if tuv is not None and 0<=tuv[0]<img.shape[1] and 0<=tuv[1]<img.shape[0]:
        t=(int(tuv[0]),int(tuv[1]));s=max(6,int(10*scale));cv2.line(img,(t[0]-s,t[1]-s),(t[0]+s,t[1]+s),(255,255,255),3);cv2.line(img,(t[0]-s,t[1]+s),(t[0]+s,t[1]-s),(255,255,255),3)
        cv2.line(img,(t[0]-s,t[1]-s),(t[0]+s,t[1]+s),(0,80,230),2);cv2.line(img,(t[0]-s,t[1]+s),(t[0]+s,t[1]-s),(0,80,230),2)
    return img
def views_and_cloud(ds_name,row,pts,regs,top,T,width=480):
    import cv2,base64
    out=[];rng=np.random.default_rng(0)
    if ds_name=='MVGT':
        with np.load(row['cache_path']) as z:RT=z['RT'].astype(float);cloud=z['proposal_cloud']
        for i,v in enumerate(row['views']):
            raw=cv2.imread(v['image']);K=np.asarray(v['K'],float)
            if raw is None:continue
            img=cv2.undistort(raw,K,np.asarray(v['distortion'],float),None,K)
            def proj(P):
                c=P@RT[i][:,:3].T+RT[i][:,3];z=c[:,2];uv=(c@K.T)[:,:2]/np.maximum(z[:,None],1e-6);uv[z<=0]=-1;return uv
            sc=width/img.shape[1];img=cv2.resize(img,(width,int(img.shape[0]*sc)),interpolation=cv2.INTER_AREA)
            img=overlay(img,proj(pts)*sc,regs,top,proj(np.asarray([T]))[0]*sc,sc*4)
            out.append(dict(name=v.get('camera',f'view{i}'),jpg=base64.b64encode(cv2.imencode('.jpg',img,[cv2.IMWRITE_JPEG_QUALITY,78])[1]).decode()))
    else:
        from experiments.gfie_c0400_v1 import common as gf
        img=cv2.imread(row['rgb']);K=gf.K0
        proj=lambda P:(P@K.T)[:,:2]/np.maximum(P[:,2:3],1e-6)
        sc=width/img.shape[1];img=cv2.resize(img,(width,int(img.shape[0]*sc)),interpolation=cv2.INTER_AREA)
        img=overlay(img,proj(pts)*sc,regs,top,proj(np.asarray([T]))[0]*sc,sc*4)
        out.append(dict(name='Kinect RGB',jpg=base64.b64encode(cv2.imencode('.jpg',img,[cv2.IMWRITE_JPEG_QUALITY,78])[1]).decode()))
        D=np.load(row['depth']).astype(np.float32)*gf.CM;D[~np.isfinite(D)|(D<=0)]=0
        vv,uu=np.mgrid[3:gf.H0:6,3:gf.W0:6];zz=D[vv,uu];m=zz>0
        cloud=np.stack([(uu[m]+.5-gf.CX)/gf.FX*zz[m],(vv[m]+.5-gf.CY)/gf.FY*zz[m],zz[m]],-1)
    cloud=cloud[rng.choice(len(cloud),min(6000,len(cloud)),replace=False)]
    return out,np.round(cloud,0).astype(int).tolist()
@torch.no_grad()
def export(m,spec,ds_name,fold,n):
    m.eval();va=Dataset(ds_name,fold,spec,'val');vi=va.usable_indices();pick=vi[np.linspace(0,len(vi)-1,n).astype(int)]
    x,y,ids=va.batch(pick,'cuda');p=m(x);out=[];rows={r['sample_id']:r for r in va.rows}
    for j,sid in enumerate(ids):
        mk=x['query_mask'][j].cpu().numpy();pts=x['query_xyz_m'][j].cpu().numpy()[mk];A=p['assignment'][j].cpu().numpy()[mk]
        P=p['region_prob'][j].cpu().numpy();mu=p['region_xyz'][j].cpu().numpy();eye=x['eye_xyz'][j].cpu().numpy().astype(float)
        T=y['target_xyz'][j].cpu().numpy().astype(float);used=A.sum(0)>1e-3
        out.append(dict(dataset=ds_name,fold=fold,sample_id=sid,eye=eye.round(2).tolist(),target=T.round(2).tolist(),
            points=pts.round(1).tolist(),region=A.argmax(1).tolist(),region_conf=A.max(1).round(3).tolist(),
            centroids=mu.round(1).tolist(),region_prob=P.round(4).tolist(),region_used=used.tolist(),top_region=int(P.argmax()),
            output=p['gaze_xyz_m'][j].cpu().numpy().round(2).tolist(),
            rays={k:v[j].cpu().numpy().round(5).tolist() for k,v in [('initial',torch.nn.functional.normalize(x['direction_world'].float(),dim=-1)),('round1',p['ray_round1']),('round2',p['auxiliary_direction'])]},
            error_cm=float(np.linalg.norm(p['gaze_xyz_m'][j].cpu().numpy()-T))))
        out[-1]['views'],out[-1]['cloud']=views_and_cloud(ds_name,rows[sid],pts,A.argmax(1).tolist(),int(P.argmax()),T)
    return out
def main(a):
    cases=[]
    for ds_name,fold in [('MVGT','Lab'),('GFIE','official')]:
        ck=OUT/'vis_c6'/f'warm_{ds_name}.pt';spec=VARIANTS['C0600']
        if ck.exists():m,_=build(spec,42);m.load_state_dict(torch.load(ck,map_location='cpu'));m.cuda()
        else:m,spec=warm(ds_name,fold,a.warm);torch.save(m.state_dict(),ck)
        cases+=export(m,spec,ds_name,fold,a.n)
    write(OUT/'vis_c6'/'cases.json',dict(warm_steps=a.warm,spec=VARIANTS['C0600'],cases=cases,utc=now()))
    print('cases',len(cases),[round(c['error_cm'],1) for c in cases])
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--warm',type=int,default=1000);ap.add_argument('--n',type=int,default=4);main(ap.parse_args())
