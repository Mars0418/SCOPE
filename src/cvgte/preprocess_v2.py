"""V2 shared label-free cache: RetinaFace, MapAnything, P95 and full feature maps."""
import hashlib
import json
import os
from pathlib import Path
import time
import traceback
import numpy as np
from .geometry import project, triangulate, directions_to_world, cone_rays, scene_scale
from .preprocess import canonical_camera, undistort_pixel, sample_maps_torch, write_json_atomic
from .sampling import radial_interval, generate_queries, unproject_depth, align_camera_centers
from .eyes import estimate_eye

def make_cache_v2(row, networks, config):
    import cv2
    from PIL import Image
    import torch
    size=config['image_size'][0]
    views=row['views']
    if len(views)!=6 or [v['camera'] for v in views]!=[f'Cam{i}' for i in range(1,7)]:
        raise ValueError('requires_six_ordered_source_images')
    if not row['minimum_two_heads']: raise ValueError('fewer_than_two_head_boxes')
    cameras,images,heads,head_boxes,ids,fallback=[],[],[],[],[],[]
    boxes, detections=[],[]
    head_available=np.array([v['head_bbox_xyxy'] is not None for v in views],bool)
    eye_config=config['eye_detection']
    for i,view in enumerate(views):
        raw=cv2.imread(view['image'],cv2.IMREAD_COLOR)
        if raw is None: raise ValueError('unreadable_image:'+view['image'])
        raw=cv2.cvtColor(raw,cv2.COLOR_BGR2RGB)
        Korig=np.asarray(view['K'],np.float64)
        K=canonical_camera(view,size)
        dist=np.asarray(view['distortion'],np.float64)
        if not dist.size: dist=np.zeros(5)
        small=cv2.resize(raw,(size,size),interpolation=cv2.INTER_AREA)
        images.append(Image.fromarray(cv2.undistort(small,K,dist,None,K)))
        cameras.append({'K':K,'RT':np.asarray(view['RT'],np.float64),'width':size,'height':size})
        box=view['head_bbox_xyxy']
        if box is None:
            boxes.append(None);fallback.append([np.nan,np.nan])
            detections.append({'accepted':False,'reason':'no_head_box'})
            continue
        x1,y1,x2,y2=box
        corners=np.array([[x1,y1],[x2,y1],[x1,y2],[x2,y2]])
        corrected=undistort_pixel(corners,view,Korig)
        corrected_box=np.r_[corrected.min(0),corrected.max(0)]
        full=cv2.undistort(raw,Korig,dist,None,Korig)
        heads.append(Image.fromarray(full));head_boxes.append(corrected_box.tolist());ids.append(i)
        scaled=undistort_pixel(corners,view,K)
        boxes.append(np.clip(np.r_[scaled.min(0),scaled.max(0)]/size,0,1).tolist())
        fx,fy=config['eye_fallback']
        fallback.append(undistort_pixel([[x1+fx*(x2-x1),y1+fy*(y2-y1)]],view,K)[0])
        detection=networks['eyes'].infer(full,corrected_box,eye_config)
        if detection.get('accepted'):
            # Landmarks already lie on full UNDISTORTED image: scale only.
            p=np.asarray(detection['landmarks_full_undistorted'])
            detection['eyes']=(p[:2]*np.array([size/view['width'],size/view['height']])).tolist()
        detections.append(detection)
    eye,errors,eye_info=estimate_eye(detections,cameras,fallback,ids,eye_config)
    camera_directions=networks['gat'].infer(heads,head_boxes).detach().cpu().numpy()
    direction=directions_to_world(camera_directions,[cameras[i]['RT'] for i in ids],np.diag(config['gat_opencv_basis']))
    RT=np.asarray([c['RT'] for c in cameras],np.float32)
    K=np.asarray([c['K'] for c in cameras],np.float32)
    ext=np.tile(np.eye(4,dtype=np.float32),(6,1,1));ext[:,:3]=RT
    geometry=networks['geometry'].infer([np.asarray(im) for im in images],ext,K)
    if len(geometry)!=6: raise ValueError('mapanything_wrong_view_count')
    poses=np.asarray([g['pose'] for g in geometry])
    scale_align,rot_align,trans_align,pose_residual,rotation_errors=align_camera_centers(poses,np.linalg.inv(ext))
    if pose_residual > config['geometry_alignment']['maximum_center_relative_rms']:
        raise ValueError(f'mapanything_pose_alignment_residual:{pose_residual:.5f}')
    if np.max(rotation_errors)>config['geometry_alignment']['maximum_rotation_error_degrees']:
        raise ValueError(f'mapanything_pose_rotation_error:{np.max(rotation_errors):.3f}')
    yy,xx=np.mgrid[:size,:size]
    pixels=np.stack([xx,yy,np.ones_like(xx)],-1)
    depth,masks,world=[],[],[]
    for i,g in enumerate(geometry):
        mapping=pixels @ (np.asarray(g['K']) @ np.linalg.inv(K[i])).T
        mx=(mapping[...,0]/mapping[...,2]).astype(np.float32)
        my=(mapping[...,1]/mapping[...,2]).astype(np.float32)
        # Recovered camera-Z, never depth-along-ray, matched to canonical K.
        d=cv2.remap(np.asarray(g['depth'],np.float32)*scale_align,mx,my,cv2.INTER_LINEAR)
        m=cv2.remap(np.asarray(g['mask'],np.uint8),mx,my,cv2.INTER_NEAREST).astype(bool)
        m &= np.isfinite(d) & (d>0)
        d=np.where(m,d,0).astype(np.float32)
        depth.append(d);masks.append(m)
        world.append(unproject_depth(d,K[i],RT[i]))
    depth,masks,world=np.asarray(depth),np.asarray(masks),np.asarray(world)
    scale=scene_scale(eye,RT)
    minimum=scale*config.get('head_margin_scene_fraction',.03)
    interval=radial_interval(eye,world,masks,minimum,config['radial_percentile'])
    rays=cone_rays(direction,config['rays_grid'],config['spread_degrees']).astype(np.float32)
    gazelle,semantic=networks['gazelle'].infer(images,boxes)
    semantic=semantic.detach().to(torch.float16).cpu().numpy()
    if not np.isfinite(semantic).all(): raise ValueError('nonfinite_frozen_semantic_map')
    values={'cache_version':np.int32(2),'semantic':semantic,'depth_m':depth,
        'depth_valid':masks,'K':K,'RT':RT,'image_hw':np.full((6,2),size,np.float32),
        'scene_scale_m':np.float32(scale),'eye_xyz_m':eye.astype(np.float32),
        'direction_world':direction.astype(np.float32),'rays_world':rays,
        'points_per_ray':np.int32(config['points_per_ray']),
        'distance_interval_m':interval,'head_available':head_available,
        'camera_directions_gat':camera_directions.astype(np.float32),
        'eye_reprojection_error_px':errors.astype(np.float32),
        'eye_details_json':np.asarray(json.dumps(dict(eye_info,detections=detections))),
        'depth_scale':np.float32(scale_align),'geometry_pose_relative_rms':np.float32(pose_residual),
        'geometry_rotation_error_degrees':rotation_errors.astype(np.float32),
        'geometry_alignment_rotation':rot_align.astype(np.float32),
        'geometry_alignment_translation':trans_align.astype(np.float32)}
    # Uniform reference points/mask are diagnostics only; no sampled semantic cache.
    points=generate_queries(values,row['sample_id'],jitter=False)
    valid=[]
    for i,c in enumerate(cameras):
        pixel,z=project(points,c['K'],c['RT'])
        uv=pixel/size
        safe=np.nan_to_num(uv,nan=-10,posinf=10,neginf=-10).astype(np.float32)
        surface=sample_maps_torch(depth[i:i+1,None],safe[None]).numpy()[0,:,0]
        valid.append((z>0)&np.isfinite(uv).all(-1)&(uv>=0).all(-1)&(uv<=1).all(-1)&(surface>0))
    values['query_xyz_m']=points
    values['valid']=np.asarray(valid)
    if not values['valid'].any(): raise ValueError('no_valid_uniform_query_projection')
    uv_p,inout=[],[]
    for heat,prob in zip(gazelle['heatmap'],gazelle['inout']):
        heat=heat[0].detach().float().cpu().numpy()
        iy,ix=np.unravel_index(np.argmax(heat),heat.shape)
        uv_p.append([(ix+.5)/heat.shape[1],(iy+.5)/heat.shape[0]])
        inout.append(float(prob[0].detach().cpu()))
    uv_p,inout=np.asarray(uv_p,np.float32),np.asarray(inout,np.float32)
    pseudo_valid=head_available&(inout>=config['pseudo_in_threshold'])
    angular=np.full(6,np.nan,np.float32)
    for i,c in enumerate(cameras):
        p0,z0=project(eye,c['K'],c['RT']);p1,z1=project(eye+.01*scale*direction,c['K'],c['RT'])
        a,b=p1-p0,uv_p[i]*size-p0
        if z0>0 and z1>0 and np.linalg.norm(a)>1e-6 and np.linalg.norm(b)>1e-6:
            angular[i]=np.rad2deg(np.arccos(np.clip(a@b/(np.linalg.norm(a)*np.linalg.norm(b)),-1,1)))
            pseudo_valid[i]&=angular[i]<=config['pseudo_direction_filter_degrees']
    values.update(pseudo_uv=uv_p,pseudo_location_valid=pseudo_valid,pseudo_inout=inout,
        pseudo_inout_valid=head_available,pseudo_direction_error_deg=angular)
    return values

def process_v2(records,output,project_root,config,limit_per_scene=None,limit_per_split=None):
    import torch
    from .adapters import OriginalGazelle,GaTDirection
    from .adapters_v2 import RetinaFaceEyes,MapAnythingGeometry
    output=Path(output);(output/'cache').mkdir(parents=True,exist_ok=True)
    root=Path(project_root)
    assets=json.loads((root/'outputs/assets/manifest.json').read_text())
    newer=json.loads((root/'outputs/assets/manifest_v2.json').read_text())
    provenance={'version':'mvgt-full-maps-v2','configuration':config,
        'asset_sha256':{k:v['sha256'] for k,v in assets['assets'].items()},
        'v2_asset_sha256':{k:v['sha256'] for k,v in newer['assets'].items()},
        'input_gt_policy':'head_bbox_only; no released eye/target GT; face quality inferred from image',
        'query_sampling':'full frozen maps; per-sample per-epoch distance jitter; uniform eval',
        'coordinate_unit':config['coordinate_unit'],
        'source_sha256':{n:hashlib.sha256((root/'src/cvgte'/n).read_bytes()).hexdigest()
            for n in ['preprocess_v2.py','adapters_v2.py','sampling.py','eyes.py','geometry.py','adapters.py','data.py']}}
    digest=hashlib.sha256(json.dumps(provenance,sort_keys=True).encode()).hexdigest()
    old=output/'provenance.json'
    if old.exists() and json.loads(old.read_text()).get('provenance_sha256')!=digest:
        raise RuntimeError('V2 output source/config changed; use new output directory')
    write_json_atomic(old,dict(provenance,provenance_sha256=digest))
    if not torch.cuda.is_available(): raise RuntimeError('Allocated CUDA GPU required')
    torch.set_num_threads(config.get('cpu_threads',6))
    networks={'gazelle':OriginalGazelle(root),'gat':GaTDirection(root),
        'eyes':RetinaFaceEyes(root),'geometry':MapAnythingGeometry(root)}
    counts={'ready':0,'failed':0,'resumed':0};groups={}
    with (output/'manifest.jsonl').open('w',buffering=1) as manifest,(output/'failures.jsonl').open('w',buffering=1) as failures:
        for row in records:
            group=row['scene']+':'+row['split'] if limit_per_split is not None else row['scene']
            budget=limit_per_split if limit_per_split is not None else limit_per_scene
            if budget is not None and groups.get(group,0)>=budget: continue
            groups[group]=groups.get(group,0)+1
            path=output/'cache'/(row['sample_id'].replace('/','__')+'.npz')
            started=time.time()
            try:
                resume=False
                if path.exists():
                    with np.load(path,allow_pickle=False) as a:
                        resume=int(a.get('cache_version',0))==2 and str(a['provenance_sha256'])==digest
                    if not resume: raise RuntimeError('Existing cache differs; refusing overwrite')
                if resume: counts['resumed']+=1
                else:
                    value=make_cache_v2(row,networks,config)
                    temporary=path.with_suffix('.npz.part')
                    with temporary.open('wb') as fp:
                        np.savez(fp,**value,provenance_sha256=np.asarray(digest))
                    os.replace(temporary,path)
                with np.load(path,allow_pickle=False) as a:
                    eye_info=json.loads(str(a['eye_details_json']))
                    details={'pseudo_location_count':int(a['pseudo_location_valid'].sum()),
                        'pseudo_inout_count':int(a['pseudo_inout_valid'].sum()),
                        'valid_query_count':int(a['valid'].any(0).sum()),
                        'eye_method':eye_info['method'],'eye_fallback_reason':eye_info['fallback_reason'],
                        'eye_reprojection_mean_px':float(a['eye_reprojection_error_px'].mean()),
                        'radial_distance_interval':a['distance_interval_m'].tolist(),
                        'geometry_pose_relative_rms':float(a['geometry_pose_relative_rms'])}
                record={k:row[k] for k in ['sample_id','scene','subject','split','views']}
                record.update(cache_path=str(path),cache_version=2,coordinate_unit=config['coordinate_unit'],
                    units_verified=False,cameras=[v['camera'] for v in row['views']],
                    provenance_sha256=digest,input_valid=True,**details)
                manifest.write(json.dumps(record)+'\n');counts['ready']+=1
                print(json.dumps({'sample_id':row['sample_id'],'seconds':round(time.time()-started,2),**details,**counts}),flush=True)
            except Exception as e:
                failures.write(json.dumps({'sample_id':row['sample_id'],'reason':str(e),
                    'error_type':type(e).__name__,'traceback':traceback.format_exc()})+'\n')
                counts['failed']+=1
                print(json.dumps({'sample_id':row['sample_id'],'failed_reason':str(e),**counts}),flush=True)
            write_json_atomic(output/'progress.json',dict(counts,attempted_by_scene=groups,last_sample_id=row['sample_id']))
    return counts
