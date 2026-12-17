"""EgoBody GaT+W1 initial-direction diagnosis (label-using, analysis only): per-view GaT error, W1 vs equal-weight vs oracle best
view, error vs view angle psi (angle between gaze-direction estimate and the camera-from-eye direction) and head size.
python -m experiments.c0500_ray_v1.diag_egodir"""
import json
import numpy as np
from .common import *
from . import egobody as eb
def ang(a,b):a=np.asarray(a,float);b=np.asarray(b,float);return float(np.degrees(np.arccos(np.clip(a@b/np.linalg.norm(a)/np.linalg.norm(b),-1,1))))
def main():
    man={r['sample_id']:r for r in eb.rows()};out={}
    per=[];rec={'W1':[],'equal':[],'oracle':[],'best_alpha':[]}
    for l in open(eb.G/'fused.jsonl'):
        f=json.loads(l);r=man[f['sample_id']];E=np.asarray(r['eye_cm']);g=np.asarray(r['target_cm'])-E
        d=[np.asarray(x['direction_world']) for x in f['detail']];errs=[ang(x,g) for x in d]
        p=eb.pcg(f['sample_id'])
        for x,e in zip(f['detail'],errs):
            j=x['camera_index'];box=p['head_bbox_norm'][j]*[1920,1080,1920,1080]
            per.append(dict(split=r['split'],err=e,psi=x['psi_deg'],alpha=x['alpha'],box_px=float(box[2]-box[0]),raw_norm=x['raw_norm']))
        rec['W1'].append((r['split'],f['initial_angle_deg']));rec['equal'].append((r['split'],ang(np.mean([u/np.linalg.norm(u) for u in d],0),g)))
        rec['oracle'].append((r['split'],min(errs)));rec['best_alpha'].append((r['split'],errs[int(np.argmax([x['alpha'] for x in f['detail']]))]))
    for k,v in rec.items():out[k]={s:float(np.mean([e for sp,e in v if sp==s])) for s in ['train','val','test']}
    P=[x for x in per if x['split']=='test'];e=np.array([x['err'] for x in P]);psi=np.array([x['psi'] for x in P]);bx=np.array([x['box_px'] for x in P])
    out['test_views']=len(P);out['per_view_mean']=float(e.mean());out['per_view_median']=float(np.median(e))
    out['by_psi']={f'{a}-{b}':dict(n=int(((psi>=a)&(psi<b)).sum()),mean_err=float(e[(psi>=a)&(psi<b)].mean()) if ((psi>=a)&(psi<b)).any() else None) for a,b in [(0,45),(45,90),(90,135),(135,181)]}
    q=np.percentile(bx,[0,25,50,75,100])
    out['by_head_box_px']={f'{q[i]:.0f}-{q[i+1]:.0f}':float(e[(bx>=q[i])&(bx<=q[i+1])].mean()) for i in range(4)}
    out['note']='psi = angle between the per-view GaT world direction and the eye->camera direction (W1 cosine); psi>90 means the head is predicted to look away from that camera.'
    write(OUT/'diag_egobody_direction.json',out);print(json.dumps(out,indent=1))
if __name__=='__main__':main()
