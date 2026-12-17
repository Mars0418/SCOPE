"""Extract frozen GaT (Swin3D stage3) per-view head features exactly as preprocess_v2 crops them; verify directions vs cache.
Also pools cached SigLIP2 (32x24) features over an enlarged person region (head box widened, extended downward) as body/context."""
import os,sys,json,math
from pathlib import Path
import numpy as np,torch,cv2
from multiprocessing.pool import ThreadPool
from cvgte import factorial_train as ft, factorial_inputs as fi, semantic_study as ss
from cvgte.preprocess import undistort_pixel
from cvgte.adapters import GaTDirection
ROOT=fi.ROOT;OUT=ROOT/'outputs/mv_direction_fusion_v1/features';OUT.mkdir(parents=True,exist_ok=True)
rows={}
for f in fi.FOLDS:
    for r in ft.ds.rows_for(f):rows[r['sample_id']]=r
rows=list(rows.values())
shard=int(os.environ.get('SHARD','0'));nshard=int(os.environ.get('NSHARD','1'));rows=rows[shard::nshard]
gat=GaTDirection(ROOT,device=os.environ.get('DEVICE','cuda'))
def load(row):
    heads,boxes,ids=[],[],[]
    for i,view in enumerate(row['views']):
        box=view.get('head_bbox_xyxy')
        if box is None:continue
        raw=cv2.cvtColor(cv2.imread(view['image'],cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)
        K=np.asarray(view['K'],np.float64);dist=np.asarray(view['distortion'],np.float64)
        if not dist.size:dist=np.zeros(5)
        x1,y1,x2,y2=box;c=undistort_pixel(np.array([[x1,y1],[x2,y1],[x1,y2],[x2,y2]]),view,K)
        heads.append(cv2.undistort(raw,K,dist,None,K));boxes.append(np.r_[c.min(0),c.max(0)].tolist());ids.append(i)
    return heads,boxes,ids
feat={}
def hook(m,i,o):feat['x']=o
gat.model.encoder.register_forward_hook(hook)
pool=ThreadPool(6)
def chunks():
    for i in range(0,len(rows),4):
        part=rows[i:i+4]
        for r,l in zip(part,pool.map(load,part)):yield r,l
for n,(row,(heads,boxes,ids)) in enumerate(chunks()):
    sid=row['sample_id'];name=sid.replace('/','__')
    if not ids:np.savez_compressed(OUT/(name+'.npz'),ids=np.zeros(0,int));continue
    d=gat.infer(heads,boxes).cpu().numpy()                      # camera-frame unit directions (GaT basis)
    fmap=feat['x'].float().mean(2)                              # B x 768 x 7 x 7
    pooled=fmap.mean((-2,-1)).cpu().numpy();spatial=torch.nn.functional.adaptive_avg_pool2d(fmap,3).cpu().numpy()
    with np.load(row['feature_cache_path']) as z:cached=z['camera_directions_gat'];head=z['head_available']
    match=bool(len(cached)==len(d) and np.allclose(cached,d,atol=2e-3) and list(np.flatnonzero(head))==ids)
    # body/context from cached SigLIP2 map
    with np.load(ss.FEAT/'siglip2'/(name+'.npz')) as z:keys=list(z.files);S=z[keys[0]]
    ctx=[]
    for i in ids:
        v=row['views'][i];x1,y1,x2,y2=v['head_bbox_xyxy'];w,h=x2-x1,y2-y1;W,H=v['width'],v['height']
        m=S[i] if S.ndim==4 else S                                # expected (6,C,24,32) or (6,24,32,C)
        if m.shape[0]!=1152:m=np.moveaxis(m,-1,0)
        C_,gh,gw=m.shape;bx=[max(0,x1-w),min(W,x2+w)];by=[max(0,y1-.5*h),min(H,y2+3*h)]
        a=slice(int(by[0]/H*gh),max(int(by[0]/H*gh)+1,int(math.ceil(by[1]/H*gh))));b=slice(int(bx[0]/W*gw),max(int(bx[0]/W*gw)+1,int(math.ceil(bx[1]/W*gw))))
        ctx.append(m[:,a,b].reshape(C_,-1).mean(1))
    np.savez_compressed(OUT/(name+'.npz'),ids=np.array(ids),gat_dir=d.astype(np.float32),gat_pooled=pooled.astype(np.float16),
        gat_spatial3=spatial.astype(np.float16),ctx_siglip=np.array(ctx,np.float16),boxes_undist=np.array(boxes,np.float32),match_cache=match)
    if n%100==0:print(shard,n,len(rows),'match',match,'siglip keys',keys,S.shape,flush=True)
print('DONE',shard,flush=True)
