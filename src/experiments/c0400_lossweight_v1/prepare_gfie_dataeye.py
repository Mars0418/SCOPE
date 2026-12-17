"""GFIE inputs rebuilt with the DATASET eye (annotation eye_X/Y/Z, Kinect camera frame, metres -> cm), per 2026-10-26 rule.
Identical to gfie_c0400_v1/prepare.py `prep` except eye = row['eye_cm'] (no head-box/depth eye). Everything that depends on the eye is
rebuilt: GaT/W1 fused direction (fuse_views uses eye), scene scale S=||eye||, distance interval, WSE400 candidates (cone apex), head condition
(local frame etc.), stored eye_xyz. Reused unchanged (eye-independent): SigLIP2 + GaT raw features, r0, manifest, labels.
Old cache outputs/gfie_c0400_v1 is read-only here.
python -m experiments.c0400_lossweight_v1.prepare_gfie_dataeye prep|finalize   (prep: SHARD/NSHARD/NPROC env)"""
import os,sys,json,time,glob,collections
import numpy as np,cv2
from multiprocessing import Pool
from experiments.gfie_c0400_v1 import prepare as old
from experiments.gfie_c0400_v1.common import BASE as OLD,feat_path,RT6,views6,KR,RH,RW,H0,W0
from cvgte import w_series as w1, factorial_inputs as fi
from cvgte.w3_candidate_study import input_mask
from experiments.gaze_interaction_v1 import sampling
BASE=OLD.parent/'c0400_lossweight_v1/gfie_dataeye';unit=old.unit;backproject=old.backproject
def input_path(sid):return BASE/'inputs'/(sid.replace('/','__')+'.npz')
def headbox_eye(row,D):
    x1,y1,x2,y2=row['head_bbox_xyxy'];w,h=x2-x1,y2-y1
    inner=D[int(y1+.2*h):int(y1+.6*h)+1,int(x1+.3*w):int(x1+.7*w)+1];inner=inner[inner>0]
    if not len(inner):inner=D[y1:y2+1,x1:x2+1];inner=inner[inner>0]
    return backproject(x1+.5*w,y1+.4*h,float(np.median(inner))) if len(inner) else None
def prep(args):
    row,r0=args;sid=row['sample_id'];out=input_path(sid);out.parent.mkdir(parents=True,exist_ok=True)
    rec=dict(sample_id=sid,split=row['split'],scene=row['scene'],usable=False,reason=None,eye_source='dataset eye_X/Y/Z (cm)')
    try:
        f=np.load(feat_path(sid));raw=f['gat_raw'].astype(float)
        D=np.load(row['depth']).astype(np.float32)*old.CM;D[~np.isfinite(D)|(D<=0)]=0
        eye=np.asarray(row['eye_cm'],float)
        if not (np.isfinite(eye).all() and eye[2]>0):rec['reason']='invalid_dataset_eye';return rec
        RT=RT6();views=views6(row);head=np.zeros(6,bool);head[0]=True
        direction,detail,cancel=w1.fuse_views(views,unit(raw)[None],head,RT,eye,np.array([np.linalg.norm(raw)]),r0)
        S=float(np.linalg.norm(eye))
        vv,uu=np.mgrid[3:H0:6,3:W0:6];z=D[vv,uu];m=z>0;cloud=backproject(uu[m]+.5,vv[m]+.5,z[m]).astype(np.float32)
        Dr=cv2.resize(D,(RW,RH),interpolation=cv2.INTER_NEAREST)
        dist=np.linalg.norm(cloud-eye,axis=1);interval=np.array([.03*S,float(np.percentile(dist,95))],np.float32)
        points,ids,meta=sampling.select(cloud,eye,direction,interval,S,sid,400)
        a=dict(K=np.repeat(KR[None],6,0).astype(np.float32),RT=RT,image_hw=np.tile([RH,RW],(6,1)).astype(np.float32),
               depth_m=np.zeros((6,RH,RW),np.float32),depth_valid=np.zeros((6,RH,RW),bool))
        a['depth_m'][0]=Dr;a['depth_valid'][0]=Dr>0
        mask=input_mask(points,a) if len(points) else np.zeros(0,bool)
        cond=fi.head_condition(dict(views=views),eye.astype(np.float32),direction,RT,detail)
        T=np.array(row['target_cm']);hb=headbox_eye(row,D)
        tu,tv=row['gaze_uv'];zt=D[int(min(max(tv,0),H0-1)),int(min(max(tu,0),W0-1))]
        rec.update(candidates=int(len(points)),supported=int(mask.sum()),
            headbox_eye_minus_dataset_eye_cm=float(np.linalg.norm(hb-eye)) if hb is not None else None,
            init_dir_err_deg=float(np.degrees(np.arccos(np.clip(unit(direction)@unit(T-eye),-1,1)))),
            nearest_candidate_cm=float(np.linalg.norm(points-T,axis=1).min()) if len(points) else None,
            gt_depth_minus_target_z_cm=float(zt-T[2]) if zt>0 else None,scale_cm=S,interval_cm=interval.tolist(),pool=meta['pool'])
        np.savez(out,points=points,mask=mask,eye_xyz=eye.astype(np.float32),direction_world=np.asarray(direction,np.float32),scene_scale_m=np.float32(S),
            distance_interval_m=interval,depth0=Dr.astype(np.float16),**{k:v for k,v in cond.items() if k!='eye_xyz'})
        rec.update(usable=bool(mask.any()),reason=None if mask.any() else 'no_supported_candidate')
    except Exception as e:
        rec['reason']='error: '+repr(e)[:300]
    return rec
if __name__=='__main__':
    rows=json.load(open(OLD/'manifest.json'));(BASE/'inputs').mkdir(parents=True,exist_ok=True);stage=sys.argv[1]
    if stage=='prep':
        shard,nshard=int(os.environ.get('SHARD',0)),int(os.environ.get('NSHARD',1));r0=json.load(open(OLD/'r0.json'))['r0']
        mine=rows[shard::nshard][:int(os.environ.get('LIMIT',10**9))];t=time.time()
        with Pool(int(os.environ.get('NPROC',8))) as p:recs=p.map(prep,[(r,r0) for r in mine],chunksize=8)
        with open(BASE/f'audit_{shard:02d}.jsonl','w') as f:
            for r in recs:f.write(json.dumps(r)+'\n')
        print('shard',shard,len(recs),'usable',sum(r['usable'] for r in recs),'sec',round(time.time()-t),flush=True)
    elif stage=='finalize':
        recs=[json.loads(l) for f in sorted(glob.glob(str(BASE/'audit_*.jsonl'))) for l in open(f)]
        assert len(recs)==len(rows) and len({r['sample_id'] for r in recs})==len(rows)
        with open(BASE/'input_audit.jsonl','w') as f:
            for r in recs:f.write(json.dumps(r)+'\n')
        ok=[r for r in recs if r['usable']];hb=[r['headbox_eye_minus_dataset_eye_cm'] for r in ok if r['headbox_eye_minus_dataset_eye_cm'] is not None]
        summ=dict(total=len(recs),usable=len(ok),usable_by_split=dict(collections.Counter(r['split'] for r in ok)),
            reasons=dict(collections.Counter(r['reason'] for r in recs if not r['usable'])),eye_source='dataset eye_X/Y/Z',
            headbox_minus_dataset_eye_cm=dict(mean=float(np.mean(hb)),median=float(np.median(hb)),p90=float(np.percentile(hb,90)),n=len(hb)),
            init_dir_err_deg_mean=float(np.mean([r['init_dir_err_deg'] for r in ok])),
            nearest_candidate_cm_median=float(np.median([r['nearest_candidate_cm'] for r in ok])),covered25=float(np.mean([r['nearest_candidate_cm']<25 for r in ok])))
        json.dump(summ,open(BASE/'prepared.json','w'),indent=1);print(json.dumps(summ,indent=1))
