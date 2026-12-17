"""MVDir: fuse per-view head features (frozen GaT stage3) + view geometry (+ body/context SigLIP2) with a set transformer,
then estimate one world gaze direction + concentration. Rot-MVGaze-style: every view carries its camera rotation relative
to a sample-local frame (z = GaT+W1 fused direction), output is a direction in that frame. Four-fold leave-one-scene-out;
train split fits, val split early-stops (val NLL), held-out scene only for test. GT direction = head-box eye -> GT target."""
import os,sys,json,math,time,copy
import numpy as np,torch,torch.nn as nn
from cvgte import factorial_train as ft, factorial_inputs as fi
from cvgte.direction_lookat import lookat_rotation,crop_centre_ray,GAT_BASIS
from cvgte.training import read_jsonl
ROOT=fi.ROOT;BASE=ROOT/'outputs/mv_direction_fusion_v1';FE=BASE/'features'
LAB={r['sample_id']:r for r in read_jsonl(ft.ds.V2/'evaluation_only.jsonl')}
unit=lambda v:v/np.linalg.norm(v)
V=6
def local_frame(z):
    up=np.array([0.,0.,1.]) if abs(z[2])<.9 else np.array([1.,0,0]);x=unit(np.cross(up,z));y=np.cross(z,x);return np.stack([x,y,z],1)  # columns
def build(fold,sid,row):
    z=np.load(FE/(sid.replace('/','__')+'.npz'));ids=z['ids']
    if not len(ids):return None
    c=fi.cached(fold,sid);E=np.array(c['eye_xyz'],float);w1=unit(np.array(c['direction_world'],float));L=local_frame(w1)
    with np.load(row['cache_path']) as q:RT=q['RT'].astype(float)
    geo=np.zeros((V,9+3+3+4),np.float32);ga=np.zeros((V,768),np.float32);cx=np.zeros((V,1152),np.float32);m=np.zeros(V,bool)
    for j,i in enumerate(ids[:V]):
        R,t=RT[i,:,:3],RT[i,:,3];view=row['views'][i]
        A=lookat_rotation(crop_centre_ray(view))@GAT_BASIS
        Rl=L.T@R.T@A                                      # GaT-crop frame -> local frame
        g=unit(L.T@R.T@unit(A@unit(z['gat_dir'][j])));toc=unit(L.T@(-R.T@t-E))
        x1,y1,x2,y2=view['head_bbox_xyxy'];W,H=view['width'],view['height']
        geo[j]=np.r_[Rl.ravel(),g,toc,[g@toc,np.log(max((x2-x1)*(y2-y1),1))/2-5,float(x1<=2 or y1<=2 or x2>=W-2 or y2>=H-2),np.log(np.linalg.norm(-R.T@t-E)/float(c['scene_scale_m']))]]
        ga[j]=z['gat_pooled'][j];cx[j]=z['ctx_siglip'][j];m[j]=True
    T=LAB.get(sid,{}).get('target_3d') or {}
    tgt=(L.T@unit(np.array(T['xyz_m'])-E)).astype(np.float32) if T.get('valid') else None
    return dict(sid=sid,geo=geo,gat=ga,ctx=cx,mask=m,tgt=tgt,L=L,w1=w1)

def logC3(k):return torch.log(k)-math.log(2*math.pi)-torch.log1p(-torch.exp(-2*k))-k
class MVDir(nn.Module):
    def __init__(s,use_gat,use_ctx,d=128):
        super().__init__();s.use_gat,s.use_ctx=use_gat,use_ctx
        s.geo=nn.Sequential(nn.Linear(19,d),nn.GELU(),nn.Linear(d,d))
        if use_gat:s.gp=nn.Sequential(nn.LayerNorm(768),nn.Dropout(.1),nn.Linear(768,d))
        if use_ctx:s.cp=nn.Sequential(nn.LayerNorm(1152),nn.Dropout(.1),nn.Linear(1152,d))
        s.tok=nn.Parameter(torch.zeros(1,1,d));s.enc=nn.TransformerEncoder(nn.TransformerEncoderLayer(d,4,2*d,.1,batch_first=True,norm_first=True),2)
        s.out=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,4));nn.init.zeros_(s.out[1].weight);nn.init.zeros_(s.out[1].bias)
    def forward(s,b):
        h=s.geo(b['geo'])
        if s.use_gat:h=h+s.gp(b['gat'])
        if s.use_ctx:h=h+s.cp(b['ctx'])
        x=torch.cat([s.tok.expand(len(h),-1,-1),h],1);pad=torch.cat([torch.zeros(len(h),1,dtype=torch.bool,device=h.device),~b['mask']],1)
        o=s.out(s.enc(x,src_key_padding_mask=pad)[:,0])
        v=o[:,:3]+torch.tensor([0.,0.,1.],device=o.device);mu=v/v.norm(dim=1,keepdim=True);kap=torch.exp(3.5+o[:,3].clamp(-5,4));return mu,kap
def batchify(items,dev,drop=0.):
    b={k:torch.tensor(np.stack([it[k] for it in items])).to(dev) for k in ['geo','gat','ctx','mask']}
    if drop>0:
        keep=(torch.rand(b['mask'].shape,device=dev)>drop)&b['mask'];none=keep.sum(1)==0
        keep[none]=b['mask'][none];b['mask']=keep
    b['tgt']=torch.tensor(np.stack([it['tgt'] for it in items])).to(dev);return b
def nll(mu,kap,t):return -(logC3(kap)+kap*(mu*t).sum(1))
def ang(mu,t):return torch.rad2deg(torch.arccos((mu*t).sum(1).clamp(-1,1)))
def run(fold,variant,seed,data,dev):
    torch.manual_seed(seed);np.random.seed(seed)
    tr,va,te=[data[s] for s in ('train','val','test')]
    model=MVDir('gat' in variant,'ctx' in variant).to(dev);opt=torch.optim.AdamW(model.parameters(),3e-4,weight_decay=1e-2)
    best=(1e9,None,0);bad=0;hist=[]
    vb=batchify(va,dev)
    for ep in range(200):
        model.train();perm=np.random.permutation(len(tr))
        for i in range(0,len(tr),64):
            b=batchify([tr[k] for k in perm[i:i+64]],dev,.3);mu,k=model(b);loss=nll(mu,k,b['tgt']).mean()
            opt.zero_grad();loss.backward();opt.step()
        model.eval()
        with torch.no_grad():mu,k=model(vb);vl=nll(mu,k,vb['tgt']).mean().item();va_ang=ang(mu,vb['tgt']).mean().item()
        hist.append(dict(epoch=ep,val_nll=vl,val_angle=va_ang))
        if vl<best[0]:best=(vl,copy.deepcopy(model.state_dict()),ep);bad=0
        else:
            bad+=1
            if bad>=20:break
    model.load_state_dict(best[1]);model.eval();tb=batchify(te,dev)
    with torch.no_grad():mu,k=model(tb);e=ang(mu,tb['tgt']).cpu().numpy();k=k.cpu().numpy();t=tb['tgt']
    cdf=(1-np.exp(-k*(1-np.cos(np.radians(e)))))/(1-np.exp(-2*k))
    w1e=np.degrees(np.arccos(np.clip(t[:,2].cpu().numpy(),-1,1)))
    preds=[dict(sid=it['sid'],err=float(a),kappa=float(kk),w1_err=float(w),dir_world=(it['L']@m).tolist()) for it,a,kk,w,m in zip(te,e,k,w1e,mu.cpu().numpy())]
    return dict(fold=fold,variant=variant,seed=seed,best_epoch=best[2],epochs=len(hist),test_mean=float(e.mean()),test_median=float(np.median(e)),
        w1_mean=float(w1e.mean()),cov68=float((cdf<=.68).mean()),cov95=float((cdf<=.95).mean()),history=hist),preds,best[1]
if __name__=='__main__':
    dev=os.environ.get('DEVICE','cuda');variants=os.environ.get('VARIANTS','geo,geo_gat,geo_gat_ctx').split(',');seeds=[42,43]
    out=BASE/'runs';out.mkdir(parents=True,exist_ok=True);results=[]
    for fold in fi.FOLDS:
        data={'train':[],'val':[],'test':[]}
        for r in ft.ds.rows_for(fold):
            it=build(fold,r['sample_id'],r)
            if it is not None and it['tgt'] is not None:data[r['split']].append(it)
        print(fold,{k:len(v) for k,v in data.items()},flush=True)
        for v in variants:
            for s in seeds:
                res,preds,sd=run(fold,v,s,data,dev);results.append(res)
                d=out/fold/v/f'seed{s}';d.mkdir(parents=True,exist_ok=True)
                json.dump(res,open(d/'result.json','w'),indent=1);torch.save(sd,d/'best.pt')
                with open(d/'predictions.jsonl','w') as f:
                    for p in preds:f.write(json.dumps(p)+'\n')
                print(fold,v,s,'test %.2f (W1 %.2f) best_ep %d cov68 %.2f'%(res['test_mean'],res['w1_mean'],res['best_epoch'],res['cov68']),flush=True)
    summ={}
    for v in variants:
        per_seed=[np.mean([r['test_mean'] for r in results if r['variant']==v and r['seed']==s]) for s in seeds]
        summ[v]=dict(macro_by_seed=per_seed,mean=float(np.mean(per_seed)),std=float(np.std(per_seed)),
            per_fold={f:float(np.mean([r['test_mean'] for r in results if r['variant']==v and r['fold']==f])) for f in fi.FOLDS},
            cov68=float(np.mean([r['cov68'] for r in results if r['variant']==v])),cov95=float(np.mean([r['cov95'] for r in results if r['variant']==v])))
    summ['W1_macro']=float(np.mean([np.mean([r['w1_mean'] for r in results if r['fold']==f]) for f in fi.FOLDS]))
    json.dump(summ,open(BASE/'summary.json','w'),indent=1);print(json.dumps(summ,indent=1))
