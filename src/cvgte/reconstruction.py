"""Joint reconstruction adapters and point-cloud processing in calibrated raw units."""
import sys
from pathlib import Path
import cv2
import numpy as np
from .sampling import align_camera_centers, unproject_depth
ROOT=Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project')

def align_native(points, poses, known_poses):
    scale,rotation,translation,rms,angles=align_camera_centers(poses,known_poses)
    aligned=(np.asarray(points,float)@rotation.T)*scale+translation
    return aligned.astype(np.float32),dict(scale=float(scale),rotation=rotation.tolist(),
        translation=translation.tolist(),camera_center_relative_rms=float(rms),
        camera_rotation_error_degrees=angles.tolist())

class NativeMapAnything:
    def __init__(self):
        from .adapters_v2 import MapAnythingGeometry
        self.adapter=MapAnythingGeometry(ROOT)
    def infer(self,images,K,poses):
        import torch
        K=np.asarray(K,np.float32);poses=np.asarray(poses,np.float32)
        from mapanything.utils.image import preprocess_inputs
        h,w=images.shape[1:3]
        views=preprocess_inputs([dict(img=im,intrinsics=K[i],camera_poses=poses[i],
            is_metric_scale=False) for i,im in enumerate(images)],resize_mode='fixed_size',size=(w,h))
        with torch.inference_mode():
            preds=self.adapter.model.infer(views,memory_efficient_inference=True,minibatch_size=1,
                use_amp=True,amp_dtype='bf16',apply_mask=True,mask_edges=True,
                apply_confidence_mask=True,confidence_percentile=10,
                ignore_calibration_inputs=False,ignore_pose_inputs=False,ignore_pose_scale_inputs=True)
        def a(x):return x.detach().float().cpu().numpy()[0]
        native=np.stack([a(p['pts3d']) for p in preds])
        cameras=np.stack([a(p['camera_poses']) for p in preds])
        outK=np.stack([a(p['intrinsics']) for p in preds])
        depth=np.stack([a(p['depth_z']).squeeze(-1) for p in preds])
        valid=np.stack([a(p['mask']).squeeze(-1).astype(bool) for p in preds])
        points,alignment=align_native(native,cameras,poses)
        # Original depth-only projection is retained solely to diagnose its difference.
        officialRT=np.linalg.inv(poses)[:,:3]
        old=np.stack([unproject_depth(depth[i]*alignment['scale'],outK[i],officialRT[i]) for i in range(6)])
        dist=np.linalg.norm(points-old,axis=-1)
        return dict(points=points,native_points=native,predicted_poses=cameras,K=outK,
            depth=depth*alignment['scale'],valid=valid,
            confidence=np.stack([a(p['conf']) for p in preds]),alignment=alignment,
            geometry_kind='native_pts3d_global_Sim3_to_official_cameras',
            diagnostics={'native_vs_official_depth_unprojection_median_raw_unit':float(np.median(dist[valid])),
                'native_vs_official_depth_unprojection_p95_raw_unit':float(np.percentile(dist[valid],95)),
                'native_output_keys':list(preds[0]),'joint_input_view_count':len(views)})

class JointDA3:
    def __init__(self):
        sys.path.insert(0,str(ROOT/'src/vendor/depth-anything-3/src'))
        from depth_anything_3.api import DepthAnything3
        self.model=DepthAnything3.from_pretrained(str(ROOT/'models/da3-large-1.1'),
            local_files_only=True).eval().cuda()
    def infer(self,images,K,poses):
        output=self.model.inference(list(images),extrinsics=np.linalg.inv(poses),intrinsics=K,
            align_to_input_ext_scale=True,process_res=images.shape[2],
            process_res_method='upper_bound_resize',export_dir=None,infer_gs=False)
        depth=np.asarray(output.depth);outK=np.asarray(output.intrinsics)
        ext=np.asarray(output.extrinsics)
        if ext.shape[-2:]==(3,4):
            e=np.tile(np.eye(4),(len(ext),1,1));e[:,:3]=ext;ext=e
        points=np.stack([unproject_depth(depth[i],outK[i],ext[i,:3]) for i in range(6)])
        confidence=np.asarray(output.conf) if output.conf is not None else np.ones_like(depth)
        valid=np.isfinite(depth)&(depth>0)&np.isfinite(confidence)
        for i in range(6):
            threshold=np.percentile(confidence[i][valid[i]],10) if valid[i].any() else np.inf
            valid[i]&=confidence[i]>=threshold
            # Relative local depth edge exclusion, same threshold as other two.
            delta=np.maximum(np.abs(np.diff(depth[i],axis=0,prepend=depth[i,:1])),
                np.abs(np.diff(depth[i],axis=1,prepend=depth[i,:,:1])))
            valid[i]&=delta<=.03*np.maximum(depth[i],1e-8)
        _,alignment=align_native(points,np.linalg.inv(ext),poses)
        return dict(points=points.astype(np.float32),native_points=points.astype(np.float32),
            predicted_poses=np.linalg.inv(ext),K=outK,depth=depth,confidence=confidence,valid=valid,
            alignment=alignment,geometry_kind='DA3_joint_pose_conditioned_depth_official_export_alignment',
            diagnostics={'joint_input_view_count':6,'model':'DA3-LARGE-1.1',
                'confidence_rule':'bottom 10 percent + 3 percent relative depth edge removal'})

class JointPi3X:
    def __init__(self):
        sys.path.insert(0,str(ROOT/'src/vendor/pi3'))
        from pi3.models.pi3x import Pi3X
        from safetensors.torch import load_file
        self.model=Pi3X(use_multimodal=True).eval()
        self.model.load_state_dict(load_file(str(ROOT/'models/pi3x/model.safetensors')),strict=True)
        self.model.requires_grad_(False).cuda()
    def infer(self,images,K,poses):
        import torch
        from pi3.utils.geometry import depth_normal_edge,recover_intrinsic_from_rays_d
        imgs=torch.from_numpy(images.astype(np.float32)/255).permute(0,3,1,2)[None].cuda()
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            output=self.model(imgs=imgs,intrinsics=torch.as_tensor(K,dtype=torch.float32,device='cuda')[None],
                poses=torch.as_tensor(poses,dtype=torch.float32,device='cuda')[None])
            conf=torch.sigmoid(output['conf'][...,0])
            valid=conf>.1
            valid &= ~depth_normal_edge(output['local_points'],rtol=.03,mask=valid)
            predictedK=recover_intrinsic_from_rays_d(
                torch.nn.functional.normalize(output['local_points'],dim=-1),force_center_principal_point=False)
        def a(x):return x.detach().float().cpu().numpy()[0]
        native=a(output['points']);cameras=a(output['camera_poses'])
        points,alignment=align_native(native,cameras,poses)
        depth=a(output['local_points'])[...,2]*alignment['scale']
        return dict(points=points,native_points=native,predicted_poses=cameras,K=a(predictedK),
            depth=depth,valid=a(valid).astype(bool),confidence=a(conf),alignment=alignment,
            geometry_kind='native_Pi3X_points_global_Sim3_to_official_cameras',
            diagnostics={'joint_input_view_count':6,'native_output_keys':list(output),
                'confidence_rule':'official sigmoid(conf)>0.1 + depth_normal_edge rtol 0.03'})

def correspondence_filter(points,valid,K,poses,relative_tolerance=.03):
    """Accept support from >=1 other view; no surface averaging or hidden inpainting."""
    points=np.asarray(points);valid=np.asarray(valid)&np.isfinite(points).all(-1)
    n,h,w=valid.shape;RT=np.linalg.inv(poses)[:,:3]
    support=np.zeros(valid.shape,np.uint8);tested=np.zeros(valid.shape,np.uint8)
    distances=[];relative_errors=[]
    for i in range(n):
        idx=np.flatnonzero(valid[i]);p=points[i].reshape(-1,3)[idx]
        total=np.zeros(len(p),np.uint8);available=np.zeros(len(p),np.uint8)
        for j in range(n):
            if i==j:continue
            cam=p@RT[j,:,:3].T+RT[j,:,3];pix=cam@K[j].T
            z=cam[:,2]
            with np.errstate(divide='ignore',invalid='ignore'):
                uv=pix[:,:2]/pix[:,2:]
            safe=np.isfinite(uv).all(1)&(z>0)&(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h)
            q=np.flatnonzero(safe)
            if not len(q):continue
            xy=np.rint(uv[q]).astype(int);xy[:,0]=np.clip(xy[:,0],0,w-1);xy[:,1]=np.clip(xy[:,1],0,h-1)
            good=valid[j,xy[:,1],xy[:,0]];q=q[good];xy=xy[good]
            if not len(q):continue
            other=points[j,xy[:,1],xy[:,0]]
            othercam=other@RT[j,:,:3].T+RT[j,:,3]
            relative=np.abs(othercam[:,2]-z[q])/np.maximum(z[q],1e-8)
            # Behind the visible target surface = occluded; excluded from consistency denominator.
            visible=z[q]<=othercam[:,2]*(1+relative_tolerance)
            available[q[visible]]+=1
            dist=np.linalg.norm(other-p[q],axis=-1)
            agree=(relative<=relative_tolerance)&(dist<=relative_tolerance*np.maximum(z[q],1e-8))
            total[q[agree]]+=1
            relative_errors.extend(relative[visible][::20].tolist())
            distances.extend(dist[visible][::20].tolist())
        support[i].reshape(-1)[idx]=total;tested[i].reshape(-1)[idx]=available
    refined=valid&(support>=1)
    def summary(values):
        return {'median':float(np.median(values)),'p95':float(np.percentile(values,95))} if values else None
    return refined,support,dict(rule='one other view supports within 3 percent camera-depth and 3D distance',
        raw_valid_points=int(valid.sum()),consistent_points=int(refined.sum()),
        consistency_retention=float(refined.sum()/max(valid.sum(),1)),
        comparable_points=int((valid&(tested>0)).sum()),
        crossview_relative_depth_error=summary(relative_errors),crossview_point_distance_raw_unit=summary(distances))

def voxel_merge(points,rgb,size):
    if not len(points):return points,rgb
    keys=np.floor(points/size).astype(np.int64)
    _,ids=np.unique(keys,axis=0,return_index=True)
    return points[ids],rgb[ids]

def write_ply(path,points,rgb):
    vertices=np.empty(len(points),dtype=[('x','<f4'),('y','<f4'),('z','<f4'),('red','u1'),('green','u1'),('blue','u1')])
    for k,n in enumerate(['x','y','z']):vertices[n]=points[:,k]
    for k,n in enumerate(['red','green','blue']):vertices[n]=rgb[:,k]
    with Path(path).open('wb') as f:
        f.write(('ply\nformat binary_little_endian 1.0\ncomment calibrated raw unit; not verified metres\n'
            f'element vertex {len(points)}\nproperty float x\nproperty float y\nproperty float z\n'
            'property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n').encode())
        vertices.tofile(f)
