"""Stage 2 (CPU): depth -> raster + cloud (cm), head-box eye from depth, GaT/W1 direction, angular-density WSE400, head condition, labels.
No GT is used to build inputs; GT only enters labels and diagnostics."""
import os,sys,json,time
import numpy as np,cv2
from multiprocessing import Pool
sys.path.insert(0,'/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project/src')
from experiments.gfie_c0400_v1.common import *
from cvgte import w_series as w1, factorial_inputs as fi
from cvgte.w3_candidate_study import input_mask
from experiments.gaze_interaction_v1 import sampling
unit=lambda v:v/np.linalg.norm(v)
def backproject(u,v,z):return np.stack([(u-CX)/FX*z,(v-CY)/FY*z,z],-1)
def prep(args):
    row,r0=args;sid=row['sample_id'];out=input_path(sid);out.parent.mkdir(parents=True,exist_ok=True)
    rec=dict(sample_id=sid,split=row['split'],scene=row['scene'],usable=False,reason=None)
    try:
        f=np.load(feat_path(sid));raw=f['gat_raw'].astype(float)
        D=np.load(row['depth']).astype(np.float32)*CM;D[~np.isfinite(D)|(D<=0)]=0
        # eye from head box (0.5,0.4) with median depth of the inner box
        x1,y1,x2,y2=row['head_bbox_xyxy'];w,h=x2-x1,y2-y1
        inner=D[int(y1+.2*h):int(y1+.6*h)+1,int(x1+.3*w):int(x1+.7*w)+1];inner=inner[inner>0]
        if not len(inner):inner=D[y1:y2+1,x1:x2+1];inner=inner[inner>0]
        if not len(inner):rec['reason']='no_head_depth';return rec
        eye=backproject(x1+.5*w,y1+.4*h,float(np.median(inner)))
        RT=RT6();views=views6(row);head=np.zeros(6,bool);head[0]=True
        direction,detail,cancel=w1.fuse_views(views,unit(raw)[None],head,RT,eye,np.array([np.linalg.norm(raw)]),r0)
        S=float(np.linalg.norm(eye))
        # cloud at stride 6 from full-res depth; raster 448x252 (nearest)
        vv,uu=np.mgrid[3:H0:6,3:W0:6];z=D[vv,uu];m=z>0;cloud=backproject(uu[m]+.5,vv[m]+.5,z[m]).astype(np.float32)
        Dr=cv2.resize(D,(RW,RH),interpolation=cv2.INTER_NEAREST)
        dist=np.linalg.norm(cloud-eye,axis=1);interval=np.array([.03*S,float(np.percentile(dist,95))],np.float32)
        points,ids,meta=sampling.select(cloud,eye,direction,interval,S,sid,400)
        a=dict(K=np.repeat(KR[None],6,0).astype(np.float32),RT=RT,image_hw=np.tile([RH,RW],(6,1)).astype(np.float32),
               depth_m=np.zeros((6,RH,RW),np.float32),depth_valid=np.zeros((6,RH,RW),bool))
        a['depth_m'][0]=Dr;a['depth_valid'][0]=Dr>0
        mask=input_mask(points,a) if len(points) else np.zeros(0,bool)
        cond=fi.head_condition(dict(views=views),eye.astype(np.float32),direction,RT,detail)
        T=np.array(row['target_cm']);Eo=np.array(row['eye_cm'])
        tu,tv=row['gaze_uv'];zt=D[int(min(max(tv,0),H0-1)),int(min(max(tu,0),W0-1))]
        rec.update(candidates=int(len(points)),supported=int(mask.sum()),
            eye_err_cm=float(np.linalg.norm(eye-Eo)),init_dir_err_deg=float(np.degrees(np.arccos(np.clip(unit(direction)@unit(T-eye),-1,1)))),
            nearest_candidate_cm=float(np.linalg.norm(points-T,axis=1).min()) if len(points) else None,
            gt_depth_minus_target_z_cm=float(zt-T[2]) if zt>0 else None,scale_cm=S,interval_cm=interval.tolist(),pool=meta['pool'])
        np.savez(out,points=points,mask=mask,eye_xyz=eye.astype(np.float32),direction_world=np.asarray(direction,np.float32),scene_scale_m=np.float32(S),
            distance_interval_m=interval,depth0=Dr.astype(np.float16),**{k:v for k,v in cond.items() if k!='eye_xyz'})
        rec.update(usable=bool(mask.any()),reason=None if mask.any() else 'no_supported_candidate')
    except Exception as e:
        rec['reason']='error: '+repr(e)[:300]
    return rec
def label(row):
    uv=np.zeros((6,2));uv[0]=[row['gaze_uv'][0]/W0,row['gaze_uv'][1]/H0];lv=[True]+[False]*5
    inside=bool(0<=uv[0][0]<=1 and 0<=uv[0][1]<=1)
    return dict(sample_id=row['sample_id'],split=row['split'],uv=uv.tolist(),location_valid=[inside]+[False]*5,inout=[1.0]+[0.0]*5,
        inout_valid=[False]*6,target_xyz=row['target_cm'],target_valid=True,common_localization=inside)
if __name__=='__main__':
    rows=json.load(open(BASE/'manifest.json'));(BASE/'inputs').mkdir(exist_ok=True)
    stage=sys.argv[1]
    if stage=='r0':
        norms=[float(np.linalg.norm(np.load(feat_path(r['sample_id']))['gat_raw'])) for r in rows if r['split']=='train']
        json.dump(dict(r0=float(np.median(norms)),n=len(norms)),open(BASE/'r0.json','w'));print('r0',np.median(norms))
    elif stage=='prep':
        shard,nshard=int(os.environ.get('SHARD',0)),int(os.environ.get('NSHARD',1));r0=json.load(open(BASE/'r0.json'))['r0']
        mine=rows[shard::nshard][:int(os.environ.get('LIMIT',10**9))];t=time.time()
        with Pool(int(os.environ.get('NPROC',8))) as p:recs=p.map(prep,[(r,r0) for r in mine],chunksize=8)
        with open(BASE/f'audit_{shard:02d}.jsonl','w') as f:
            for r in recs:f.write(json.dumps(r)+'\n')
        print('shard',shard,len(recs),'usable',sum(r['usable'] for r in recs),'sec',round(time.time()-t),flush=True)
    elif stage=='finalize':
        import glob,collections
        recs=[json.loads(l) for f in sorted(glob.glob(str(BASE/'audit_*.jsonl'))) for l in open(f)]
        with open(BASE/'input_audit.jsonl','w') as f:
            for r in recs:f.write(json.dumps(r)+'\n')
        for s in ['train','val','test']:
            with open(BASE/f'labels_{s}.jsonl','w') as f:
                for r in rows:
                    if r['split']==s:f.write(json.dumps(label(r))+'\n')
        ok=[r for r in recs if r['usable']]
        summ=dict(total=len(recs),usable=len(ok),reasons=dict(collections.Counter(r['reason'] for r in recs if not r['usable'])),
            eye_err_cm_median=float(np.median([r['eye_err_cm'] for r in ok])),init_dir_err_deg_mean=float(np.mean([r['init_dir_err_deg'] for r in ok])),
            nearest_candidate_cm_median=float(np.median([r['nearest_candidate_cm'] for r in ok])),covered25=float(np.mean([r['nearest_candidate_cm']<25 for r in ok])),
            target_off_depth_surface_gt10cm=float(np.mean([abs(r['gt_depth_minus_target_z_cm'])>10 for r in ok if r['gt_depth_minus_target_z_cm'] is not None])))
        json.dump(summ,open(BASE/'prepared.json','w'),indent=1);print(json.dumps(summ,indent=1))
