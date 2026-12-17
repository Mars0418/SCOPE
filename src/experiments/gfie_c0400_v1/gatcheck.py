"""Diagnose GaT on GFIE: per-frame angle vs GT (eye->target) under several coordinate conventions, on a sample of frames (CPU)."""
import sys,json,numpy as np,cv2,torch
sys.path.insert(0,'/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project/src')
from experiments.gfie_c0400_v1.common import *
from cvgte.adapters import GaTDirection
from cvgte.direction_lookat import lookat_rotation,crop_centre_ray,GAT_BASIS
torch.set_num_threads(8)
rows=json.load(open(BASE/'manifest.json'));rng=np.random.default_rng(0)
pick=[rows[i] for i in rng.choice(len(rows),int(sys.argv[1]) if len(sys.argv)>1 else 40,replace=False)]
gat=GaTDirection(ROOT,device='cpu');u=lambda v:v/np.linalg.norm(v)
ang=lambda a,b:float(np.degrees(np.arccos(np.clip(u(a)@u(b),-1,1))))
res=[]
for r in pick:
    raw=cv2.cvtColor(cv2.imread(r['rgb']),cv2.COLOR_BGR2RGB)
    s=gat.transform({'images':[np.array(raw,copy=True)],'head_bbox':[r['head_bbox_xyxy']]})['images']
    with torch.inference_mode():g=gat.model(s[None])['gaze'][0,0].numpy()
    gt=u(np.array(r['target_cm'])-np.array(r['eye_cm']))     # camera frame (GFIE, OpenCV-like: x right, y down, z fwd)
    A=lookat_rotation(crop_centre_ray(view0(r)))
    cands={'basis+lookat(used)':A@GAT_BASIS@u(g),'basis only':GAT_BASIS@u(g),'raw':u(g),'lookat only':A@u(g)}
    res.append({k:ang(v,gt) for k,v in cands.items()}|dict(box_w=r['head_bbox_xyxy'][2]-r['head_bbox_xyxy'][0],g=u(g).tolist(),gt=gt.tolist()))
for k in res[0]:
    if k in('g','gt','box_w'):continue
    a=np.array([x[k] for x in res]);print('%-20s mean %.1f median %.1f'%(k,a.mean(),np.median(a)))
G=np.array([x['g'] for x in res]);T=np.array([x['gt'] for x in res])
print('per-axis corr raw GaT vs GT (x,y,z):',[round(float(np.corrcoef(G[:,i],T[:,i])[0,1]),2) for i in range(3)])
print('GT dir mean',T.mean(0).round(2),'GaT raw mean',G.mean(0).round(2))
print('box width median',np.median([x['box_w'] for x in res]))
