"""GFIE single-view inputs in the six-view C0400 interface (view 0 real Kinect, views 1-5 masked dummies behind every point)."""
import csv,json
from pathlib import Path
import numpy as np
ROOT=Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project');DATA=ROOT/'data/gfie_v1';BASE=ROOT/'outputs/gfie_c0400_v1'
W0,H0=1920,1080;RW,RH=448,252;SW,SH=512,288          # original image, depth/geometry raster, SigLIP2 input (16:9)
FX,FY,CX,CY=[float(v) for v in np.load(DATA/'CameraKinect.npy')]
K0=np.array([[FX,0,CX],[0,FY,CY],[0,0,1.]])
KR=np.diag([RW/W0,RH/H0,1.])@K0                        # K of the 448x252 raster
STRIDE={'train':4,'valid':2,'test':2}
CM=100.
def manifest():
    out=[]
    for split in ['train','valid','test']:
        for r in csv.DictReader(open(DATA/f'{split}_annotation.txt')):
            fr=int(r['frame_id'])
            if fr%STRIDE[split]:continue
            sc=f"scene{int(r['scene_id'])}";sid=f'{split}/{sc}/{fr:04d}'
            out.append(dict(sample_id=sid,split={'valid':'val'}.get(split,split),gfie_split=split,scene=sc,frame=fr,
                rgb=str(DATA/'rgb'/split/sc/f'{fr:04d}.jpg'),depth=str(DATA/'depth'/split/sc/f'{fr:04d}.npy'),
                head_bbox_xyxy=[int(r['h_x_min']),int(r['h_y_min']),int(r['h_x_max']),int(r['h_y_max'])],
                gaze_uv=[float(r['gaze_u']),float(r['gaze_v'])],target_cm=[float(r[k])*CM for k in ('gaze_X','gaze_Y','gaze_Z')],
                eye_uv=[float(r['eye_u']),float(r['eye_v'])],eye_cm=[float(r[k])*CM for k in ('eye_X','eye_Y','eye_Z')]))
    return out
def view0(row):return dict(camera='Kinect',image=row['rgb'],width=W0,height=H0,head_bbox_xyxy=row['head_bbox_xyxy'],K=K0.tolist(),distortion=[])
def views6(row):return [view0(row)]+[dict(camera=f'dummy{i}',image=None,width=W0,height=H0,head_bbox_xyxy=None,K=K0.tolist(),distortion=[]) for i in range(1,6)]
def RT6():
    RT=np.zeros((6,3,4),np.float32);RT[:,:,:3]=np.eye(3);RT[1:,2,3]=-1e7   # dummies: every point has z<0 -> never valid
    return RT
def feat_path(sid):return BASE/'features'/(sid.replace('/','__')+'.npz')
def input_path(sid):return BASE/'inputs'/(sid.replace('/','__')+'.npz')
