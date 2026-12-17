"""Official EgoBody inputs: current head-support annotation, measured RGB-D and SIGZ.
No target, target-in/out, annotated ray, old eye/GaT/candidate cache enters inputs.
All master-Kinect lengths converted from metres to centimetres exactly once.
"""
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from .model import correct_gat_vectors
ROOT=Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project')
CAMERAS=['master','sub_1','sub_2','sub_3','sub_4']

def examples():
    """Two deterministic train fixtures, one covering an out-of-frame annotation.
    This is a test selection only; official manifests are not changed/subsampled.
    """
    from experiments.egobody_storage_v1.dataset import DATA, rows
    spec=json.loads((DATA/'VISIBILITY.json').read_text())
    if not Path(spec['completed']).exists():raise RuntimeError('Visibility is incomplete')
    selected=[]
    with Path(spec['splits']['train']).open() as f:
        for row,line in zip(rows('train'),f):
            v=json.loads(line)
            if v['sample_id']!=row['sample_id']:raise ValueError('Visibility row mismatch')
            if not selected or any(x['target_inout']==0 for x in v['views'].values()):
                selected.append((row,v))
                if len(selected)==2:break
    if len(selected)!=2:raise RuntimeError('Missing positive/out fixture')
    return selected,spec

def build_inputs(row,visibility,gat,*,geometry=True):
    from experiments.egobody_storage_v1.dataset import DATA, calibration, point_cloud, semantic, semantic_path
    from cvgte.direction_lookat import lookat_rotation,GAT_BASIS
    from cvgte.geometry import scene_scale
    assert row['eye_source']=='hololens_head_pose_translation'
    assert visibility['rule_version']=='head-source-support-v3-head125'
    cal=calibration(row['recording'])['cameras'];eye=np.asarray(row['eye_device_master_m'])*100
    sem,header=semantic(row);sem=np.concatenate([sem,np.zeros_like(sem[:1])])
    V=6;H,W=384,512
    c=dict(semantic=sem.astype(np.float32),K=np.tile(np.eye(3),(V,1,1)).astype(np.float32),
        RT=np.zeros((V,3,4),np.float32),image_hw=np.tile([H,W],(V,1)).astype(np.float32),
        view_mask=np.zeros(V,bool),head_uv=np.zeros((V,9,2),np.float32),head_point_valid=np.zeros((V,9),bool),
        head_valid=np.zeros(V,bool),head_bbox_norm=np.zeros((V,4),np.float32),gat_valid=np.zeros(V,bool),
        rgb_support=np.zeros((V,H,W),bool),rgb_distortion=np.zeros((V,8),np.float32),
        depth_cm=np.zeros((V,H,W),np.float32),depth_valid=np.zeros((V,H,W),bool),eye_xyz_cm=eye.astype(np.float32))
    rawvec=np.zeros((V,3),np.float32);correction=np.tile(np.eye(3),(V,1,1)).astype(np.float32)
    tensors=[];head_ids=[];images=[]
    for name,member in row['exo_rgb_members'].items():
        j=CAMERAS.index(name);a=cal[name];v=visibility['views'][name];c['view_mask'][j]=True
        K=np.asarray(a['rgb_K']);dist=np.asarray(a['rgb_distortion']);rt=np.linalg.inv(np.asarray(a['rgb_to_master']))[:3];rt[:,3]*=100
        c['RT'][j]=rt;c['rgb_distortion'][j]=dist
        nw,nh=v['image_wh_px'];k=K.copy();k[0]*=W/nw;k[1]*=H/nh;c['K'][j]=k
        mx,my=cv2.initUndistortRectifyMap(k,dist,None,k,(W,H),cv2.CV_32FC1)
        c['rgb_support'][j]=(mx>=0)&(mx<W-1)&(my>=0)&(my<H-1)
        head=v['head']
        if head['input_valid']:
            box=np.asarray(head['bbox_undistorted_xyxy_px']).copy()
            box[[0,2]]=box[[0,2]].clip(0,nw);box[[1,3]]=box[[1,3]].clip(0,nh)
            if min(box[2:]-box[:2])<8:raise ValueError('Valid head has tiny crop; explicit handling needed')
            raw=cv2.imread(str(DATA/'raw'/member))
            if raw is None:raise FileNotFoundError(member)
            image=cv2.cvtColor(cv2.undistort(raw,K,dist,None,K),cv2.COLOR_BGR2RGB)
            tensors.append(gat.transform({'images':[image],'head_bbox':[box.tolist()]})['images']);head_ids.append(j)
            c['head_valid'][j]=True;c['gat_valid'][j]=True;c['head_bbox_norm'][j]=box/[nw,nh,nw,nh]
            xx,yy=np.meshgrid(box[0]+(np.arange(3)+.5)/3*(box[2]-box[0]),box[1]+(np.arange(3)+.5)/3*(box[3]-box[1]))
            c['head_uv'][j]=np.stack([xx.ravel()/nw,yy.ravel()/nh],-1);c['head_point_valid'][j]=True
            centre=(box[:2]+box[2:])/2;correction[j]=lookat_rotation(np.linalg.inv(K)@np.r_[centre,1.])@GAT_BASIS
    if not tensors:raise RuntimeError('No input-valid head')
    with torch.inference_mode():
        vals=gat.model(torch.stack(tensors).to(gat.device))['gaze'][:,0].float().cpu().numpy()
    if not np.isfinite(vals).all() or (np.linalg.norm(vals,axis=1)<1e-8).any():raise ValueError('Invalid fresh GaT output')
    rawvec[head_ids]=vals
    c['gat_vector_world']=correct_gat_vectors(torch.from_numpy(rawvec)[None],torch.from_numpy(correction)[None],torch.from_numpy(c['RT'])[None])[0].numpy()
    if not geometry:
        c['scene_scale_cm']=np.float32(scene_scale(eye,c['RT'][c['view_mask']]))
        c.pop('depth_cm');c.pop('depth_valid')
        c={k:torch.as_tensor(v)[None] for k,v in c.items()}
        return c,None,None,dict(sample_id=row['sample_id'],feature_path=str(semantic_path(row)),
            feature_raw_sha256=header['raw_sha256'],gat='fresh current-head GaT',gat_raw=rawvec.tolist())
    cloud=point_cloud(row)*100  # ALL measured-depth pixels, no sampling or voxel reduction.
    if not len(cloud):raise ValueError('Empty measured-depth cloud')
    scale=float(scene_scale(eye,c['RT'][c['view_mask']]))
    c['scene_scale_cm']=np.float32(scale)
    for j in np.flatnonzero(c['view_mask']):
        rt=c['RT'][j];cam=cloud@rt[:,:3].T+rt[:,3];z=cam[:,2];pix=cam@c['K'][j].T
        with np.errstate(divide='ignore',invalid='ignore'):uv=pix[:,:2]/pix[:,2:]
        good=(z>0)&np.isfinite(uv).all(-1)&(uv[:,0]>=0)&(uv[:,0]<W)&(uv[:,1]>=0)&(uv[:,1]<H)
        xy=np.floor(uv[good]).astype(int);depth=np.full(H*W,np.inf,np.float32)
        np.minimum.at(depth,xy[:,1]*W+xy[:,0],z[good]);depth=depth.reshape(H,W)
        valid=np.isfinite(depth)&c['rgb_support'][j]
        c['depth_cm'][j]=np.where(valid,depth,0);c['depth_valid'][j]=valid
    radius=np.linalg.norm(cloud-eye,axis=-1);interval=np.array([.03*scale,np.percentile(radius,95)],np.float32)
    c={k:torch.as_tensor(v)[None] for k,v in c.items()}
    assert not {'target_xyz_cm','target_inout','inout','ray_unit_master'} & set(c)
    evidence=dict(sample_id=row['sample_id'],split=row['split'],visibility_rule=visibility['rule_version'],
        feature_path=str(semantic_path(row)),feature_raw_sha256=header['raw_sha256'],cloud_points=len(cloud),
        eye_source=row['eye_source'],coordinate_axes='master_Kinect_RGB',coordinate_unit='cm',
        gat='fresh pretrained GaT, current 37.5cm proxy head box; raw magnitude retained',
        gat_raw=rawvec.tolist(),view_mask=c['view_mask'].tolist(),full_cloud_no_subsampling=True)
    return c,cloud,interval,evidence

def labels(row,visibility):
    io=np.zeros(6,np.float32);valid=np.zeros(6,bool)
    for name,v in visibility['views'].items():
        j=CAMERAS.index(name);io[j]=v['target_inout'];valid[j]=True
    return dict(target_xyz_cm=torch.tensor([row['target_xyz_m']],dtype=torch.float32)*100,
        target_valid=torch.tensor([row['target_valid']],dtype=torch.bool),
        inout=torch.from_numpy(io)[None],inout_valid=torch.from_numpy(valid)[None])
