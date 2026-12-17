"""V3: zero-shot egocentric gaze prior (GLC, Ego4D weights, Lai et al. BMVC22/IJCV23) on rendered eye views.
Static frame repeated 8x (GLC is a video model); center-crop protocol as GLC test. Read-only on inputs."""
import sys,types,json,math,os
from pathlib import Path
ROOT=Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project')
sys.path[:0]=[str(ROOT/'envs/glc_site'),str(ROOT/'src/vendor/GLC')]
# stubs for imports unused at inference
sys.modules['ipdb']=types.ModuleType('ipdb')
d2=types.ModuleType('detectron2');d2l=types.ModuleType('detectron2.layers');d2l.ROIAlign=object;sys.modules['detectron2']=d2;sys.modules['detectron2.layers']=d2l
fs=types.ModuleType('fairscale');fsn=types.ModuleType('fairscale.nn');fsc=types.ModuleType('fairscale.nn.checkpoint');fsc.checkpoint_wrapper=lambda m,*a,**k:m
sys.modules['fairscale']=fs;sys.modules['fairscale.nn']=fsn;sys.modules['fairscale.nn.checkpoint']=fsc
import numpy as np,torch,torch.nn.functional as F
from PIL import Image
from slowfast.config.defaults import get_cfg
from slowfast.models.build import MODEL_REGISTRY
import slowfast.models  # registers
OUT=ROOT/'outputs/egoview_validation_v1';RV=OUT/'renders';W,H=320,240
cfg=get_cfg();cfg.merge_from_file(str(ROOT/'src/vendor/GLC/configs/Ego4d/MVIT_B_16x4_CONV.yaml'));cfg.NUM_GPUS=1
model=MODEL_REGISTRY.get('GLC_Gaze')(cfg)
ck=torch.load(ROOT/'models/glc/glc_ego4d.pyth',map_location='cpu',weights_only=False)
sd={k.replace('module.',''):v for k,v in ck['model_state'].items()}
missing,unexpected=model.load_state_dict(sd,strict=False);print('missing',len(missing),'unexpected',len(unexpected),missing[:5],flush=True)
model=model.cuda().eval()
mean=torch.tensor([.45]*3).view(3,1,1,1);std=torch.tensor([.225]*3).view(3,1,1,1)
# crop: resize short side 240->256 (scale s), centre crop 256x256
s=256/H;Wr=round(W*s);x0=(Wr-256)//2
F_=(W/2)/math.tan(math.radians(50))
recs=[json.loads(l) for l in open(OUT/'per_sample.jsonl')]
recs=[r for r in recs if r.get('has_T') and r.get('T_in_view') and 'error' not in r]
def ang(u,v):  # angle of pixel ray from optical axis (deg), u,v in render pixels
    x=(u-W/2)/F_;y=(v-H/2)/F_;return np.degrees(np.arctan(np.hypot(x,y)))
def dirs(us,vs):
    d=np.stack([(us-W/2)/F_,(vs-H/2)/F_,np.ones_like(us)],-1);return d/np.linalg.norm(d,axis=-1,keepdims=True)
res=[];B=16;HM={}
for i in range(0,len(recs),B):
    batch=recs[i:i+B];clips=[]
    for r in batch:
        im=Image.open(RV/(r['sample_id'].replace('/','__')+'.png')).convert('RGB').resize((Wr,256),Image.BILINEAR)
        a=torch.from_numpy(np.asarray(im)[:,x0:x0+256]).float().div(255).permute(2,0,1)  # 3,256,256
        clips.append(((a.unsqueeze(1).repeat(1,8,1,1))-mean)/std)
    with torch.no_grad():
        logit=model([torch.stack(clips).cuda()])          # N,1,T',h,w
        p=F.softmax(logit.flatten(3)/2,dim=-1).view(logit.shape)  # frame_softmax T=2 as GLC test
        hm=p[:,0].mean(1)                                  # N,h,w
        hm=F.interpolate(hm[:,None],size=(256,256),mode='bilinear',align_corners=False)[:,0].cpu().numpy()
    for r,h in zip(batch,hm):
        HM[r['sample_id']]=h[::4,::4].astype(np.float32)
        u,v=r['T_uv'];uc=u*s-x0;vc=v*s
        rec=dict(sample_id=r['sample_id'],fold=r['fold'])
        if not(0<=uc<256 and 0<=vc<256): rec['in_crop']=False;res.append(rec);continue
        rec['in_crop']=True;hv=h[int(vc),int(uc)]
        rec['auc_glc']=float((h<hv).mean()+.5*(h==hv).mean())
        # centre prior (= GaT direction only, vMF-like with 9deg scale)
        yy,xx=np.mgrid[0:256,0:256];ur=(xx+.5+x0)/s;vr=(yy+.5)/s;A=ang(ur,vr)
        c=np.exp(-.5*(A/9.0)**2);cv=c[int(vc),int(uc)];rec['auc_center']=float((c<cv).mean()+.5*(c==cv).mean())
        gt=dirs(np.array(u),np.array(v))
        D=dirs(ur,vr)
        for name,post in [('center',c),('glc',h/h.max()),('fused',np.log(c+1e-12)+np.log(h/h.max()+1e-12))]:
            k=np.unravel_index(np.argmax(post),post.shape);rec[f'ang_{name}']=float(np.degrees(np.arccos(np.clip(D[k]@gt,-1,1))))
        rec['gt_angle_from_axis']=float(ang(u,v))
        res.append(rec)
    if i%320==0:print(i,len(recs),flush=True)
np.savez_compressed(OUT/'v3_heatmaps64.npz',ids=np.array(list(HM)),hm=np.stack(list(HM.values())),x0=x0,s=s)
with open(OUT/'v3_glc.jsonl','w') as f:
    for r in res:f.write(json.dumps(r)+'\n')
import collections
by=collections.defaultdict(list)
for r in res:
    if r.get('in_crop'):by[r['fold']].append(r)
summ={}
for fo,rs in by.items():
    summ[fo]={k:float(np.mean([r[k] for r in rs])) for k in ['auc_glc','auc_center','ang_center','ang_glc','ang_fused','gt_angle_from_axis']};summ[fo]['n']=len(rs)
summ['macro']={k:float(np.mean([summ[f][k] for f in by])) for k in ['auc_glc','auc_center','ang_center','ang_glc','ang_fused','gt_angle_from_axis']}
summ['n_total']=len(res);summ['n_in_crop']=sum(len(v) for v in by.values())
json.dump(summ,open(OUT/'v3_summary.json','w'),indent=1);print(json.dumps(summ['macro'],indent=1),summ['n_in_crop'],summ['n_total'])
