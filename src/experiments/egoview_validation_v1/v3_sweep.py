"""Leave-one-scene-out choice of fusion weight lambda and direction-prior width sigma (chosen on the other 3 scenes)."""
import json,math,numpy as np,collections
O='/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project/outputs/egoview_validation_v1'
z=np.load(O+'/v3_heatmaps64.npz');ids=list(z['ids']);HM=dict(zip(ids,z['hm']));x0=int(z['x0']);s=float(z['s'])
R={json.loads(l)['sample_id']:json.loads(l) for l in open(O+'/per_sample.jsonl')}
W,H=320,240;F=(W/2)/math.tan(math.radians(50))
yy,xx=np.mgrid[0:64,0:64];ur=((xx*4+2)+x0)/s;vr=(yy*4+2)/s
D=np.stack([(ur-W/2)/F,(vr-H/2)/F,np.ones_like(ur)],-1);D/=np.linalg.norm(D,axis=-1,keepdims=True)
A=np.degrees(np.arccos(np.clip(D[...,2],-1,1)))
lams=[0,.05,.1,.2,.3,.5,.75,1.0];sigs=[6,8,10,12,15]
err=collections.defaultdict(dict)   # (lam,sig)->fold->list
for sid in ids:
    r=R[sid];u,v=r['T_uv'];g=np.array([(u-W/2)/F,(v-H/2)/F,1.]);g/=np.linalg.norm(g)
    h=np.log(HM[sid]/HM[sid].max()+1e-12)
    for sg in sigs:
        c=-.5*(A/sg)**2
        for l in lams:
            k=np.unravel_index(np.argmax(c+l*h),c.shape);e=float(np.degrees(np.arccos(np.clip(D[k]@g,-1,1))))
            err[(l,sg)].setdefault(r['fold'],[]).append(e)
folds=sorted({R[i]['fold'] for i in ids});out={}
for f in folds:
    def score(key,fs): return np.mean([np.mean(err[key][x]) for x in fs])
    others=[x for x in folds if x!=f]
    best=min(err,key=lambda k:score(k,others));base=min([k for k in err if k[0]==0],key=lambda k:score(k,others))
    out[f]=dict(chosen=best,test_angle=float(np.mean(err[best][f])),gat_only_chosen=base,gat_only_test=float(np.mean(err[base][f])))
print(json.dumps(out,indent=1))
print('macro fused',np.mean([o['test_angle'] for o in out.values()]),'macro GaT-only',np.mean([o['gat_only_test'] for o in out.values()]))
json.dump({k:{kk:(list(vv) if isinstance(vv,tuple) else vv) for kk,vv in v.items()} for k,v in out.items()},open(O+'/v3_lambda_loso.json','w'),indent=1)
