"""GFIE 2D metrics (AUC, L2) for our 3D models, following third_party/gfie_official_v1 exactly where it is defined:
 - heatmap 64x64 (TRAIN.output_size); AUC = sklearn roc_auc of the heatmap resized with PIL NEAREST to the full 1920x1080 image
   against a one-hot GT pixel (int(u*W), int(v*H)); computed here in closed form from the 64x64 cells and their PIL-nearest
   pixel counts (identical to roc_auc_score with a single positive incl. ties; checked against sklearn on the first samples).
 - L2 (official) = || argmax(heatmap)/64 - gt_uv || (argmax cell index / 64, as utils.argmax_pts / strategy3dGazeFollowing);
   also L2 of the projected predicted 3D point (continuous), our native 2D output.
Heatmaps from the candidate probabilities p_i (supported candidates, in front of the camera, projected inside the image):
 A 'proj005S' (primary): 2D Gaussian per candidate with sigma_px = f * 0.05 S / z_i (the 3D width of the training KL target,
   projected at the candidate's depth), density-normalised, weight p_i.
 D 'surf005S': point-cloud kernel: each heatmap cell centre is back-projected with the sensed depth to a 3D point X; heat(X) =
   sum_i p_i exp(-|X - x_i|^2 / (2 (0.05 S)^2)) (cells without depth = 0).
 B 'fixed1/2/3': fixed sigma 1/2/3 heatmap pixels. C 'knn5': sigma_i = distance to the 5th nearest projected candidate (64-px units,
   clamped to [0.5, 8]).
Inference only. python -m experiments.c0500_ray_v1.gfie2d VARIANT SEED [SELECTION]"""
import sys,json,numpy as np,torch
from types import SimpleNamespace as NS
from PIL import Image
from sklearn.metrics import roc_auc_score
from .common import *
from .data import Dataset
from .train import build,run_dir
from experiments.gfie_c0400_v1 import common as gf
HM=64;W0,H0=gf.W0,gf.H0
def nearest_counts(src,dst):
    # PIL NEAREST: dst pixel x samples src floor((x+.5)*src/dst)
    idx=np.minimum(np.floor((np.arange(dst)+.5)*src/dst).astype(int),src-1);return np.bincount(idx,minlength=src),idx
CX,IX=nearest_counts(HM,W0);CY,IY=nearest_counts(HM,H0);CNT=np.outer(CY,CX).astype(np.float64);NPIX=W0*H0
def auc_closed(h,u,v):
    x=min(int(u*W0),W0-1);y=min(int(v*H0),H0-1);s=h[IY[y],IX[x]]
    below=CNT[h<s].sum();tie=CNT[h==s].sum()-1
    return (below+.5*tie)/(NPIX-1)
def auc_sklearn(h,u,v):
    m=np.zeros((H0,W0));x=min(int(u*W0),W0-1);y=min(int(v*H0),H0-1);m[y,x]=1
    sc=np.array(Image.fromarray(h.astype(np.float32)).resize((W0,H0),resample=0));return roc_auc_score(m.reshape(-1),sc.reshape(-1))
def main():
    v,seed=sys.argv[1],int(sys.argv[2]);sel=sys.argv[3] if len(sys.argv)>3 else 'best_loss'
    a=NS(dataset='GFIE',fold='official',variant=v,seed=seed);spec=VARIANTS[v];c=torch.load(run_dir(a)/(sel+'.pt'),map_location='cpu',weights_only=False)
    m,_=build(spec,seed);m.load_state_dict(c['state_dict']);m.cuda().eval()
    te=Dataset('GFIE','official',spec,'test',labels=False);ix=te.usable_indices();rows={r['sample_id']:r for r in __import__('experiments.c0500_ray_v1.gfie',fromlist=['rows']).rows()}
    gy,gx=torch.meshgrid(torch.arange(HM,device='cuda')+.5,torch.arange(HM,device='cuda')+.5,indexing='ij')
    M=['proj005S','surf005S','fixed1','fixed2','fixed3','knn5'];R={k:dict(auc=[],l2=[]) for k in M};l2c=[];skipped=0;checks=[]
    with torch.inference_mode():
        for s in range(0,len(ix),8):
            b=ix[s:s+8];x,_,ids=te.batch(b,'cuda');p=m(x)
            P=p['probabilities'].float();X=x['query_xyz_m'].float();K=x['K'][:,0].float();RT=x['RT'][:,0].float();S=x['scene_scale_m'].float()
            Xc=torch.einsum('bij,bnj->bni',RT[:,:,:3],X)+RT[:,None,:,3];z=Xc[...,2]
            pix=torch.einsum('bij,bnj->bni',K,Xc);u=pix[...,0]/z.clamp_min(1e-6)/gf.RW;vv=pix[...,1]/z.clamp_min(1e-6)/gf.RH
            ok=(z>0)&(u>=0)&(u<=1)&(vv>=0)&(vv<=1)&(P>0);w=P*ok
            G=p['gaze_xyz_m'].float();Gc=torch.einsum('bij,bj->bi',RT[:,:,:3],G)+RT[:,:,3];gp=K@Gc[...,None];gu=gp[:,0,0]/Gc[:,2]/gf.RW;gv=gp[:,1,0]/Gc[:,2]/gf.RH
            U,V=u*HM,vv*HM
            def gauss(sx,sy):
                e=torch.exp(-((gx[None,None]-U[...,None,None])**2/(2*sx[...,None,None]**2)+(gy[None,None]-V[...,None,None])**2/(2*sy[...,None,None]**2)))
                return (w[...,None,None]*e/(2*np.pi*sx*sy)[...,None,None]).sum(1)
            f=0.05*S[:,None]/z.clamp_min(1e-6)
            hm={'proj005S':gauss((K[:,0,0][:,None]*f*HM/gf.RW).clamp_min(.05),(K[:,1,1][:,None]*f*HM/gf.RH).clamp_min(.05))}
            for sg in [1,2,3]:hm[f'fixed{sg}']=gauss(torch.full_like(U,float(sg)),torch.full_like(U,float(sg)))
            d2=torch.cdist(torch.stack([U,V],-1),torch.stack([U,V],-1))+torch.where(ok,0.,1e6)[:,None,:]
            kn=d2.sort(-1).values[...,5].clamp(.5,8.);hm['knn5']=gauss(kn,kn)
            # point-cloud kernel on back-projected cell centres
            D=x['depth_m'][:,0].float();Hr,Wr=D.shape[-2:]
            pu=(gx/HM*Wr).long().clamp(max=Wr-1);pv=(gy/HM*Hr).long().clamp(max=Hr-1);dz=D[:,pv,pu]
            ray=torch.stack([(gx/HM*gf.RW-K[:,0,2,None,None])/K[:,0,0,None,None],(gy/HM*gf.RH-K[:,1,2,None,None])/K[:,1,1,None,None],torch.ones_like(dz)],-1)*dz[...,None]
            Xw=torch.einsum('bji,bhwj->bhwi',RT[:,:,:3],ray-RT[:,None,None,:,3])
            dd=((Xw[:,None]-X[:,:,None,None])**2).sum(-1)
            hm['surf005S']=((P*(P>0))[...,None,None]*torch.exp(-dd/(2*(0.05*S)[:,None,None,None]**2))).sum(1)*(dz>0)
            for j,i in enumerate(b):
                r=rows[te.rows[i]['sample_id']];tu,tv=r['gaze_uv'][0]/W0,r['gaze_uv'][1]/H0
                if not(0<=tu<1 and 0<=tv<1):skipped+=1;continue
                l2c.append(float(np.hypot(gu[j].item()-tu,gv[j].item()-tv)))
                for k in M:
                    h=hm[k][j].cpu().numpy().astype(np.float64)
                    yy,xx=np.unravel_index(h.argmax(),h.shape);R[k]['l2'].append(float(np.hypot(xx/HM-tu,yy/HM-tv)))
                    R[k]['auc'].append(auc_closed(h,tu,tv))
                    if len(checks)<12 and k in ('proj005S','fixed2'):checks.append(abs(auc_closed(h,tu,tv)-auc_sklearn(h.astype(np.float32),tu,tv)))
    res=dict(variant=v,seed=seed,selection=sel,epoch=c['epoch'],n=len(l2c),skipped_gt_outside=skipped,l2_projected_point=float(np.mean(l2c)),
             heatmaps={k:dict(auc=float(np.mean(R[k]['auc'])),l2_argmax=float(np.mean(R[k]['l2']))) for k in M},auc_closed_vs_sklearn_maxdiff=float(max(checks)) if checks else None)
    write(run_dir(a)/f'gfie2d_{sel}.json',dict(res,utc=now()));print(json.dumps(res),flush=True)
if __name__=='__main__':main()
