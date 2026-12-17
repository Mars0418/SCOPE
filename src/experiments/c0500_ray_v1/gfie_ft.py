"""GFIE step 1 (2026-11-01): fine-tune the GaT direction estimator on GFIE, then rebuild the ray candidates from the new d0.
Everything else (SigLIP2 features, depth, dataset eye, candidate rule, C5 model) is unchanged; new inputs live in OUT/inputs/GFIEft
and the C5 runs use --dataset GFIEft.
Cross-fitting so train-frame directions are out-of-fold (otherwise d0 on train is near-perfect, the ray sigma fitted on train is far
too small and C5 learns to trust d0 more than it should at test time): the 81 official train recordings are split into 4
recording-disjoint folds; model f<k> is trained on the other three folds and predicts train frames of fold k; model 'all' is trained on
all train frames and predicts val/test. All five select their checkpoint on the official val split (angle).
Target: GaT raw frame of the annotated eye->target direction, t = B L^T unit(T-E) (B = GAT_BASIS, L = look-at of the head-crop ray),
so that the unchanged w1.fuse_views(...) maps the new raw output back to world exactly as before.
Stages:
  python -m experiments.c0500_ray_v1.gfie_ft setup                 # targets, folds, crop memmap header
  python -m experiments.c0500_ray_v1.gfie_ft crops SHARD NSHARD     # uint8 head crops identical to the GaT inference transform
  python -m experiments.c0500_ray_v1.gfie_ft train FOLD [--smoke N]  # FOLD in f0..f3, all
  python -m experiments.c0500_ray_v1.gfie_ft extract FOLD
  python -m experiments.c0500_ray_v1.gfie_ft collect                # per-frame gat_raw files + direction error report
  python -m experiments.c0500_ray_v1.gfie_ft r0 | sigma | prep SHARD NSHARD NPROC | finalize   (same code as gfie.py, new paths)"""
import sys,json,time,argparse,collections
import numpy as np
from .common import *
from . import gfie
from experiments.gfie_c0400_v1 import common as gf
FT=OUT/'inputs/GFIEft';CROPS=FT/'crops.u8';RAW=FT/'raw';MODELS=FT/'models'
NF=4;MEAN=np.array([.485,.456,.406],np.float32);STD=np.array([.229,.224,.225],np.float32)
HP=dict(batch=64,lr_encoder=1e-5,lr_head=1e-4,weight_decay=.05,max_epochs=8,val_every=400,patience=8,amp='bf16',
        color_jitter=dict(brightness=.2,contrast=.2),loss='angle (rad)',seed=42)

def rows():return gfie.rows()
def unit(v):v=np.asarray(v,float);return v/np.linalg.norm(v,axis=-1,keepdims=True)
def raw_target(row):
    from cvgte.direction_lookat import GAT_BASIS,lookat_rotation,crop_centre_ray
    L=lookat_rotation(crop_centre_ray(gf.view0(row)));return GAT_BASIS@L.T@unit(np.asarray(row['target_cm'])-np.asarray(row['eye_cm']))
def setup():
    R=rows();T=np.stack([raw_target(r) for r in R]).astype(np.float32)
    scenes=sorted({r['scene'] for r in R if r['split']=='train'},key=lambda s:int(s[5:]))
    fold={s:i%NF for i,s in enumerate(scenes)}
    split=np.array([r['split'] for r in R]);f=np.array([fold.get(r['scene'],-1) if r['split']=='train' else -1 for r in R])
    FT.mkdir(parents=True,exist_ok=True);np.save(FT/'targets_raw.npy',T);np.save(FT/'fold.npy',f);np.save(FT/'split.npy',split)
    np.lib.format.open_memmap(CROPS,mode='w+',dtype=np.uint8,shape=(len(R),3,224,224))
    write(FT/'setup.json',dict(n=len(R),train_scenes=len(scenes),fold_of_scene=fold,frames_per_fold=dict(collections.Counter(f[f>=0].tolist())),
        hp=HP,utc=now()))
def transforms():
    sys.path.insert(0,str(ROOT/'src/vendor/gaze3d'))
    from src.data.components.transforms import BboxReshape,ToImage,Crop,Concatenate
    from torchvision.transforms import Compose
    return Compose([BboxReshape(square=True,ratio=-.1),ToImage(),Crop(224),Concatenate()])   # = GaTDirection.transform minus ToTensor/Normalize
def crops(sh,n):
    import cv2
    from multiprocessing.pool import ThreadPool
    tf=transforms();R=rows();M=np.load(CROPS,mmap_mode='r+');ids=list(range(sh,len(R),n));t=time.time()
    def one(i):
        r=R[i];raw=cv2.cvtColor(cv2.imread(r['rgb'],cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)
        M[i]=np.asarray(tf({'images':[raw],'head_bbox':[r['head_bbox_xyxy']]})['images'][0])
    with ThreadPool(8) as p:
        for k,_ in enumerate(p.imap_unordered(one,ids,chunksize=32)):
            if k%5000==0:print('crops',sh,k,len(ids),round(time.time()-t),flush=True)
    M.flush();(FT/f'crops_done_{sh:02d}').write_text(str(len(ids)));print('CROPS_DONE',sh,len(ids),flush=True)
def gat_model(dev):
    import torch
    from cvgte.adapters import GaTDirection
    g=GaTDirection(ROOT,device=dev);m=g.model;m.requires_grad_(True);return m
def to_input(u8,dev,train=False,gen=None):
    import torch
    x=torch.from_numpy(np.ascontiguousarray(u8)).to(dev).float().div(255)            # B,3,224,224
    if train:
        b=x.shape[0];br=1+(torch.rand(b,1,1,1,device=dev,generator=gen)*2-1)*HP['color_jitter']['brightness']
        ct=1+(torch.rand(b,1,1,1,device=dev,generator=gen)*2-1)*HP['color_jitter']['contrast']
        mu=x.mean((1,2,3),keepdim=True);x=((x*br-mu*br)*ct+mu*br).clamp(0,1)
    x=(x-torch.tensor(MEAN,device=dev)[:,None,None])/torch.tensor(STD,device=dev)[:,None,None]
    return x[:,None]                                                                   # B,T=1,3,224,224
def angle(p,t):
    import torch
    return torch.acos((torch.nn.functional.normalize(p.float(),dim=-1)*t).sum(-1).clamp(-1+1e-6,1-1e-6))
def predict(m,M,idx,dev,bs=256):
    import torch
    out=[];m.eval()
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        for s in range(0,len(idx),bs):out.append(m(to_input(M[np.sort(idx[s:s+bs])],dev))['gaze'][:,0].float().cpu().numpy())
    return np.concatenate(out)
def train(fold,smoke=0):
    import torch
    torch.manual_seed(HP['seed']);dev='cuda';M=np.load(CROPS,mmap_mode='r');T=np.load(FT/'targets_raw.npy');f=np.load(FT/'fold.npy');sp=np.load(FT/'split.npy')
    ti=np.flatnonzero((sp=='train')&((f!=int(fold[1:])) if fold!='all' else True));vi=np.flatnonzero(sp=='val')
    out=OUT/'runs/GFIEdir'/fold/'GaTft/seed42';out.mkdir(parents=True,exist_ok=True)
    if smoke:out=FT/'smoke'/fold;out.mkdir(parents=True,exist_ok=True);vi=vi[::10]
    m=gat_model(dev);enc=[p for n,p in m.named_parameters() if n.startswith('encoder')];head=[p for n,p in m.named_parameters() if not n.startswith('encoder')]
    opt=torch.optim.AdamW([dict(params=enc,lr=HP['lr_encoder']),dict(params=head,lr=HP['lr_head'])],weight_decay=HP['weight_decay'])
    Tv=torch.from_numpy(T[vi]).to(dev)
    def val():
        p=torch.from_numpy(predict(m,M,vi,dev)).to(dev);a=torch.rad2deg(angle(p,Tv)).cpu().numpy()
        return dict(angle=float(a.mean()),median=float(np.median(a)),ge20=float((a>=20).mean()))
    write(out/'config.json',dict(fold=fold,train_frames=int(len(ti)),val_frames=int(len(vi)),hp=HP,init='released GaT checkpoint (Gaze360+GFIE-free)',
        target='GaT raw frame of annotated eye->target',utc=now()))
    v0=val();hist=[dict(epoch=0,step=0,train=dict(),val=v0)];print('VAL',fold,0,json.dumps(v0),flush=True);best=v0['angle'];bad=0
    torch.save(m.state_dict(),out/'best.pt') if not smoke else None
    g=torch.Generator(device=dev);g.manual_seed(HP['seed']);rng=np.random.default_rng(HP['seed']);step=0;run=[];t0=time.time();stop=False
    total=smoke or HP['max_epochs']*(len(ti)//HP['batch'])
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda s:min(1,(s+1)/200)*.5*(1+np.cos(np.pi*min(s,total)/total)))
    while not stop:
        perm=rng.permutation(ti)
        for s in range(0,len(perm)-HP['batch']+1,HP['batch']):
            b=np.sort(perm[s:s+HP['batch']]);m.train()
            with torch.autocast('cuda',dtype=torch.bfloat16):p=m(to_input(M[b],dev,True,g))['gaze'][:,0]
            l=angle(p,torch.from_numpy(T[b]).to(dev)).mean();opt.zero_grad(set_to_none=True);l.backward();opt.step();sched.step()
            step+=1;run.append(float(l))
            if step%(smoke//4 if smoke else HP['val_every'])==0 or step>=total:
                v=val();tr=dict(angle=float(np.degrees(np.mean(run))));run=[]
                hist.append(dict(epoch=len(hist),step=step,train=tr,val=v,seconds=time.time()-t0));write(out/'history.json',hist)
                print('VAL',fold,step,json.dumps(tr),json.dumps(v),round(time.time()-t0),flush=True)
                if v['angle']<best:best=v['angle'];bad=0;torch.save(m.state_dict(),out/'best.pt') if not smoke else None
                else:bad+=1
                if bad>=HP['patience'] or step>=total:stop=True;break
    write(out/'done.json',dict(best_val_angle=best,steps=step,seconds=time.time()-t0,utc=now()))
    print('TRAIN_DONE',fold,best,flush=True)
def extract(fold):
    import torch
    dev='cuda';M=np.load(CROPS,mmap_mode='r');f=np.load(FT/'fold.npy');sp=np.load(FT/'split.npy')
    idx=np.flatnonzero(sp!='train') if fold=='all' else np.flatnonzero((sp=='train')&(f==int(fold[1:])))
    m=gat_model(dev);m.load_state_dict(torch.load(OUT/'runs/GFIEdir'/fold/'GaTft/seed42/best.pt',map_location='cpu'));idx=np.sort(idx)
    p=predict(m,M,idx,dev);RAW.mkdir(parents=True,exist_ok=True);np.savez(RAW/f'pred_{fold}.npz',idx=idx,gat_raw=p.astype(np.float32))
    print('EXTRACT_DONE',fold,len(idx),flush=True)
def collect():
    R=rows();T=np.load(FT/'targets_raw.npy');G=np.full((len(R),3),np.nan,np.float32);src=np.full(len(R),'',object)
    for fo in [f'f{k}' for k in range(NF)]+['all']:
        z=np.load(RAW/f'pred_{fo}.npz');G[z['idx']]=z['gat_raw'];src[z['idx']]=fo
    assert np.isfinite(G).all(),'missing predictions'
    old=np.stack([np.load(gfie.feat_path(r['sample_id']))['gat_raw'] for r in R]).astype(float)
    a=lambda X:np.degrees(np.arccos(np.clip((unit(X)*T).sum(-1),-1,1)))
    an,ao=a(G),a(old);sp=np.load(FT/'split.npy');rep={}
    for s in ['train','val','test']:
        k=sp==s;rep[s]=dict(n=int(k.sum()),old_mean=float(ao[k].mean()),new_mean=float(an[k].mean()),old_median=float(np.median(ao[k])),
            new_median=float(np.median(an[k])),old_ge20=float((ao[k]>=20).mean()),new_ge20=float((an[k]>=20).mean()))
    (FT/'features').mkdir(exist_ok=True)
    for i,r in enumerate(R):np.savez(FT/'features'/key(r['sample_id']),gat_raw=G[i])
    write(FT/'direction_report.json',dict(per_split=rep,source=dict(collections.Counter(src.tolist())),
        note='train = out-of-fold predictions (4 recording-disjoint folds); val/test = model trained on all train',utc=now()))
    print(json.dumps(rep,indent=1))
def check(n=128):
    """Crops memmap == GaT inference transform; released GaT on memmap crops reproduces the stored gat_raw; target sanity
    (released GaT angle vs target in raw frame == world angle of the old d0, i.e. the target convention is right)."""
    import torch,cv2
    from cvgte.adapters import GaTDirection
    R=rows();M=np.load(CROPS,mmap_mode='r');T=np.load(FT/'targets_raw.npy');idx=np.sort(np.random.default_rng(0).choice(len(R),n,replace=False))
    g=GaTDirection(ROOT,device='cuda');ref=[];
    for i in idx:
        raw=cv2.cvtColor(cv2.imread(R[i]['rgb'],cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB);ref.append(g.transform({'images':[raw],'head_bbox':[R[i]['head_bbox_xyxy']]})['images'])
    ref=torch.stack(ref).cuda();mine=to_input(M[idx],'cuda')
    with torch.inference_mode():a=g.model(ref)['gaze'][:,0].float().cpu().numpy();b=g.model(mine)['gaze'][:,0].float().cpu().numpy()
    old=np.stack([np.load(gfie.feat_path(R[i]['sample_id']))['gat_raw'] for i in idx])
    from cvgte import w_series as w1
    r0=load(gfie.G/'r0.json')['r0'];wa=[]
    for i,o in zip(idx,old):
        r=R[i];e=np.asarray(r['eye_cm'],float);d,_,_=w1.fuse_views(gf.views6(r),unit(o)[None],np.array([True]+[False]*5),gf.RT6(),e,np.array([np.linalg.norm(o)]),r0)
        wa.append(np.degrees(np.arccos(np.clip(unit(d)@unit(np.asarray(r['target_cm'])-e),-1,1))))
    ra=np.degrees(np.arccos(np.clip((unit(old)*T[idx]).sum(-1),-1,1)))
    res=dict(n=n,crop_input_maxabs=float((ref-mine).abs().max()),pred_vs_ref_maxabs=float(np.abs(a-b).max()),
        ref_vs_stored_maxdeg=float(np.degrees(np.arccos(np.clip((unit(a)*unit(old)).sum(-1),-1,1))).max()),
        target_conv_maxdiff_deg=float(np.abs(np.array(wa)-ra).max()),old_angle_mean=float(ra.mean()))
    write(FT/'check.json',res);print('CHECK',json.dumps(res),flush=True)
def patch():
    gfie.rows();gfie.G=FT;gfie.CACHE=FT/'official/cache';gfie.feat_path=lambda sid:FT/'features'/key(sid)

if __name__=='__main__':
    st=sys.argv[1]
    if st=='setup':setup()
    elif st=='crops':crops(int(sys.argv[2]),int(sys.argv[3]))
    elif st=='train':
        ap=argparse.ArgumentParser();ap.add_argument('fold');ap.add_argument('--smoke',type=int,default=0);a=ap.parse_args(sys.argv[2:]);train(a.fold,a.smoke)
    elif st=='extract':extract(sys.argv[2])
    elif st=='collect':collect()
    elif st=='check':check()
    else:
        patch()
        if st=='r0':gfie.compute_r0()
        elif st=='sigma':gfie.compute_sigma()
        elif st=='prep':
            from multiprocessing import Pool
            sh,n,npr=map(int,sys.argv[2:5]);gfie._R0.update(load(FT/'r0.json'));gfie._R0['sigma_deg']=load(FT/'ray_sigma.json')['sigma_deg']
            gfie.CACHE.mkdir(parents=True,exist_ok=True);t=time.time()
            with Pool(npr) as p:recs=p.map(gfie.prep,gfie.rows()[sh::n],chunksize=8)
            with open(FT/f'audit_{sh:02d}.jsonl','w') as fp:
                for r in recs:fp.write(json.dumps(r)+'\n')
            print('shard',sh,len(recs),'usable',sum(r['usable'] for r in recs),round(time.time()-t),flush=True)
        elif st=='finalize':
            import glob
            recs=[json.loads(l) for f in sorted(glob.glob(str(FT/'audit_*.jsonl'))) for l in open(f)]
            assert len(recs)==sum(gfie.COUNTS.values()) and len({r['sample_id'] for r in recs})==len(recs)
            with open(FT/'audit.jsonl','w') as fp:
                for r in recs:fp.write(json.dumps(r)+'\n')
            s=dict(total=len(recs),usable=sum(r['usable'] for r in recs),reasons=dict(collections.Counter(r['reason'] for r in recs if not r['usable'])),utc=now())
            for pool in ['all','ray']:s[pool]={sp:sum(r['usable'] and r[pool]['usable'] for r in recs if r['split']==sp) for sp in gfie.COUNTS}
            write(FT/'prepared.json',s);print(json.dumps(s,indent=1))
