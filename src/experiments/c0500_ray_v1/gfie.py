"""GFIE official full-frame protocol (stride 1; train 59,217 / valid 6,281 / test 6,281; official recording-disjoint split).
Separate full-frame manifest; per-frame GaT/SigLIP2 features reuse the identical legacy extraction (same code/weights) when
the frame already has one, else are extracted into OUT/inputs/GFIE/features. Dataset annotation eye for everything.
Depth raster is read from the raw depth at batch time (not duplicated in the cache) to save disk.
python -m experiments.c0500_ray_v1.gfie manifest | extract SHARD NSHARD | r0 | prep SHARD NSHARD NPROC | finalize"""
import os,sys,csv,json,time,collections
from functools import lru_cache
import numpy as np,cv2
from .common import *
from experiments.gfie_c0400_v1 import common as gf
G=OUT/'inputs/GFIE';FEAT=G/'features';CACHE=G/'official/cache'
COUNTS={'train':59217,'val':6281,'test':6281}

def build_manifest():
    out=[]
    for split in ['train','valid','test']:
        for r in csv.DictReader(open(gf.DATA/f'{split}_annotation.txt')):
            fr=int(r['frame_id']);sc=f"scene{int(r['scene_id'])}";sid=f'{split}/{sc}/{fr:04d}'
            out.append(dict(sample_id=sid,split={'valid':'val'}.get(split,split),gfie_split=split,scene=sc,frame=fr,
                rgb=str(gf.DATA/'rgb'/split/sc/f'{fr:04d}.jpg'),depth=str(gf.DATA/'depth'/split/sc/f'{fr:04d}.npy'),
                head_bbox_xyxy=[int(r['h_x_min']),int(r['h_y_min']),int(r['h_x_max']),int(r['h_y_max'])],
                gaze_uv=[float(r['gaze_u']),float(r['gaze_v'])],target_cm=[float(r[k])*gf.CM for k in ('gaze_X','gaze_Y','gaze_Z')],
                eye_uv=[float(r['eye_u']),float(r['eye_v'])],eye_cm=[float(r[k])*gf.CM for k in ('eye_X','eye_Y','eye_Z')]))
    c=collections.Counter(r['split'] for r in out);assert dict(c)==COUNTS,c
    assert len({r['sample_id'] for r in out})==len(out)
    rec={s:len({r['scene'] for r in out if r['split']==s}) for s in COUNTS}
    write(G/'manifest.json',out);write(G/'manifest_summary.json',dict(frames=dict(c),recordings=rec,stride=1,utc=now()))
    return out
@lru_cache(maxsize=1)
def rows():return load(G/'manifest.json')
def feat_path(sid):
    old=gf.feat_path(sid);return old if old.exists() else FEAT/key(sid)

def extract(shard,n):
    import torch
    from PIL import Image
    from multiprocessing.pool import ThreadPool
    from cvgte.adapters import GaTDirection
    from transformers import AutoModel
    todo=[r for r in rows()[shard::n] if not feat_path(r['sample_id']).exists()]
    FEAT.mkdir(parents=True,exist_ok=True);dev='cuda';gat=GaTDirection(ROOT,device=dev)
    sig=AutoModel.from_pretrained(ROOT/'models/siglip2-so400m-patch16-512',torch_dtype=torch.float32).vision_model.eval().to(dev)
    def ld(r):
        raw=cv2.cvtColor(cv2.imread(r['rgb'],cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB);return raw,cv2.resize(raw,(gf.SW,gf.SH),interpolation=cv2.INTER_AREA)
    pool=ThreadPool(6);B=16;t=time.time()
    for i in range(0,len(todo),B):
        b=todo[i:i+B];imgs=pool.map(ld,b)
        s=[gat.transform({'images':[np.array(raw,copy=True)],'head_bbox':[r['head_bbox_xyxy']]})['images'] for r,(raw,_) in zip(b,imgs)]
        with torch.inference_mode():
            g=gat.model(torch.stack(s).to(dev))['gaze'][:,0].float().cpu().numpy()
            x=torch.from_numpy(np.stack([q for _,q in imgs])).float().div(255).permute(0,3,1,2).to(dev);x=(x-.5)/.5
            f=sig(pixel_values=x,interpolate_pos_encoding=True).last_hidden_state.reshape(len(b),gf.SH//16,gf.SW//16,-1).permute(0,3,1,2).half().cpu().numpy()
        for r,gg,fm in zip(b,g,f):
            p=FEAT/key(r['sample_id']);tmp=p.with_suffix('.tmp.npz');np.savez(tmp,gat_raw=gg.astype(np.float32),semantic=fm);tmp.replace(p)
        if i%(B*50)==0:print('extract',shard,i,len(todo),round(time.time()-t),flush=True)
    print('EXTRACT_DONE',shard,len(todo),flush=True)

def compute_r0():
    norms=[float(np.linalg.norm(np.load(feat_path(r['sample_id']))['gat_raw'])) for r in rows() if r['split']=='train']
    write(G/'r0.json',dict(r0=float(np.median(norms)),n=len(norms),split='full official train',utc=now()))

def train_direction(row):
    from cvgte import w_series as w1
    raw=np.load(feat_path(row['sample_id']))['gat_raw'].astype(float);eye=np.asarray(row['eye_cm'],float);u=lambda v:v/np.linalg.norm(v)
    d,_,_=w1.fuse_views(gf.views6(row),u(raw)[None],np.array([True]+[False]*5),gf.RT6(),eye,np.array([np.linalg.norm(raw)]),_R0['r0'])
    return float(np.degrees(np.arccos(np.clip(u(d)@u(np.asarray(row['target_cm'])-eye),-1,1))))
def compute_sigma():
    from multiprocessing import Pool
    _R0.update(load(G/'r0.json'));tr=[r for r in rows() if r['split']=='train']
    with Pool(16) as p:a=np.array(p.map(train_direction,tr,chunksize=64))
    write(G/'ray_sigma.json',dict(n=len(a),median=float(np.median(a)),p90=float(np.percentile(a,90)),p99=float(np.percentile(a,99)),
        sigma_deg=float(np.median(a)/.6745),split='train only',utc=now()))
def depth_raster(row):
    D=np.load(row['depth']).astype(np.float32)*gf.CM;D[~np.isfinite(D)|(D<=0)]=0;return D
_R0={}
def prep(row):
    from cvgte import w_series as w1,factorial_inputs as fi
    from cvgte.w3_candidate_study import input_mask
    from . import candidates as cand
    sid=row['sample_id'];rec=dict(sample_id=sid,split=row['split'],scene=row['scene'],usable=False,reason=None,eye_source='GFIE annotation eye')
    try:
        if not feat_path(sid).exists():rec['reason']='missing_features';return rec
        raw=np.load(feat_path(sid))['gat_raw'].astype(float)
        D=depth_raster(row);eye=np.asarray(row['eye_cm'],float)
        if not(np.isfinite(eye).all() and eye[2]>0):rec['reason']='invalid_dataset_eye';return rec
        RT=gf.RT6();views=gf.views6(row);head=np.zeros(6,bool);head[0]=True
        u=lambda v:v/np.linalg.norm(v)
        direction,detail,_=w1.fuse_views(views,u(raw)[None],head,RT,eye,np.array([np.linalg.norm(raw)]),_R0['r0'])
        S=float(np.linalg.norm(eye))
        vv,uu=np.mgrid[3:gf.H0:6,3:gf.W0:6];z=D[vv,uu];m=z>0
        cloud=np.stack([(uu[m]+.5-gf.CX)/gf.FX*z[m],(vv[m]+.5-gf.CY)/gf.FY*z[m],z[m]],-1).astype(np.float32)
        if not len(cloud):rec['reason']='empty_depth';return rec
        Dr=cv2.resize(D,(gf.RW,gf.RH),interpolation=cv2.INTER_NEAREST)
        interval=np.array([.03*S,float(np.percentile(np.linalg.norm(cloud-eye,axis=1),95))],np.float32)
        ids={'all':cand.in_interval(cloud,eye,interval)};vinfo=dict(pool=int(len(ids['all'])))
        a=dict(K=np.repeat(gf.KR[None],6,0).astype(np.float32),RT=RT,image_hw=np.tile([gf.RH,gf.RW],(6,1)).astype(np.float32),
               depth_m=np.zeros((6,gf.RH,gf.RW),np.float32),depth_valid=np.zeros((6,gf.RH,gf.RW),bool))
        a['depth_m'][0]=Dr;a['depth_valid'][0]=Dr>0
        cond=fi.head_condition(dict(views=views),eye.astype(np.float32),direction,RT,detail)
        out=dict(cond,eye_xyz=eye.astype(np.float32),scene_scale_m=np.float32(S),distance_interval_m=interval,direction_world=np.asarray(direction,np.float32))
        rec.update(**vinfo,scale_cm=S)
        for pool in ['all','ray']:
            if pool=='all':pts,src,meta=cand.select(cloud,ids[pool],eye,direction,interval,S,sid)
            else:pts,src,meta=cand.ray_select(cloud,eye,direction,interval,S,sid,_R0['sigma_deg']);rec['ray_meta']=meta
            mk=input_mask(pts,a) if len(pts) else np.zeros(0,bool)
            out[f'points_{pool}']=pts.astype(np.float32);out[f'mask_{pool}']=mk
            rec[pool]=dict(selected=int(len(pts)),supported=int(mk.sum()),usable=bool(mk.any()))
        p=CACHE/key(sid);np.savez(p,**out);rec['usable']=True
    except Exception as e:rec['reason']='error: '+repr(e)[:300]
    return rec
def geometry(row,c):
    D=cv2.resize(depth_raster(row),(gf.RW,gf.RH),interpolation=cv2.INTER_NEAREST)
    f=np.load(feat_path(row['sample_id']));dm=np.zeros((6,gf.RH,gf.RW),np.float32);dm[0]=D
    sem=np.zeros((6,)+f['semantic'].shape,np.float32);sem[0]=f['semantic']
    x=dict(K=np.repeat(gf.KR[None],6,0).astype(np.float32),RT=gf.RT6(),image_hw=np.tile([gf.RH,gf.RW],(6,1)).astype(np.float32),depth_m=dm,depth_valid=dm>0)
    return x,sem
def label(row):
    uv=np.zeros((6,2));uv[0]=[row['gaze_uv'][0]/gf.W0,row['gaze_uv'][1]/gf.H0];inside=bool(0<=uv[0][0]<=1 and 0<=uv[0][1]<=1)
    return dict(sample_id=row['sample_id'],split=row['split'],uv=uv.tolist(),location_valid=[inside]+[False]*5,inout=[1.0]+[0.0]*5,
        inout_valid=[False]*6,target_xyz=row['target_cm'],target_valid=True,common_localization=inside)
@lru_cache(maxsize=1)
def labels():return {r['sample_id']:label(r) for r in rows() if r['split'] in ['train','val']}

if __name__=='__main__':
    st=sys.argv[1]
    if st=='manifest':build_manifest()
    elif st=='extract':extract(int(sys.argv[2]),int(sys.argv[3]))
    elif st=='r0':compute_r0()
    elif st=='sigma':compute_sigma()
    elif st=='prep':
        from multiprocessing import Pool
        sh,n,npr=map(int,sys.argv[2:5]);_R0.update(load(G/'r0.json'));_R0['sigma_deg']=load(G/'ray_sigma.json')['sigma_deg'];CACHE.mkdir(parents=True,exist_ok=True);t=time.time()
        with Pool(npr) as p:recs=p.map(prep,rows()[sh::n],chunksize=8)
        with open(G/f'audit_{sh:02d}.jsonl','w') as fp:
            for r in recs:fp.write(json.dumps(r)+'\n')
        print('shard',sh,len(recs),'usable',sum(r['usable'] for r in recs),round(time.time()-t),flush=True)
    elif st=='finalize':
        import glob
        recs=[json.loads(l) for f in sorted(glob.glob(str(G/'audit_*.jsonl'))) for l in open(f)]
        assert len(recs)==sum(COUNTS.values()) and len({r['sample_id'] for r in recs})==len(recs)
        with open(G/'audit.jsonl','w') as fp:
            for r in recs:fp.write(json.dumps(r)+'\n')
        s=dict(total=len(recs),usable=sum(r['usable'] for r in recs),reasons=dict(collections.Counter(r['reason'] for r in recs if not r['usable'])),utc=now())
        for pool in ['all','ray']:
            s[pool]={sp:sum(r['usable'] and r[pool]['usable'] for r in recs if r['split']==sp) for sp in COUNTS}
        write(G/'prepared.json',s);print(json.dumps(s,indent=1))
