"""Build exocentric inputs independently of target labels; measured depth is not an input."""
from __future__ import annotations
import argparse,collections,gzip,io,json,os,time,traceback
from functools import lru_cache
import numpy as np
from .base import *

@lru_cache(maxsize=1)
def gt_source():
    import importlib.util
    path=ROOT/'src/scripts/egobody_full_gt_20261021.py'
    spec=importlib.util.spec_from_file_location('egobody_frozen_gt_reader',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module

def index():
    load_index=gt_source().load_index
    assert read(GT/'independent_validation.json')['status']=='passed'
    OUT.mkdir(parents=True,exist_ok=True);STORE.mkdir(parents=True,exist_ok=True)
    if (OUT/'indexed.json').exists():
        p=read(OUT/'indexed.json')
        assert p['source_gt_sha256']==digest(GT/'gaze_gt_all.jsonl')
        assert p['inputs_sha256']==digest(OUT/'inputs.jsonl')
        return p
    ins=[];labels=[];counts=collections.Counter();vc=collections.Counter();cameras={};idx=None;rec=None
    params=read(GT/'camera_parameters.json')
    extrinsics={'sub_1':'kinect_11to12_color.json','sub_2':'kinect_13to12_color.json','sub_3':'kinect_14to12_color.json','sub_4':'kinect_15to12_color.json'}
    with (GT/'gaze_gt_all.jsonl').open() as f:
        for line in f:
            r=json.loads(line)
            if r['category']!='both':continue
            assert r['keep'] and r['recorded_surface_gap_m']<.1
            assert r['gaze_gt_source']=='recorded_distance' and r['gaze_gt_master_m']==r['recorded_point_master_m']
            if rec!=r['recording']:
                rec=r['recording'];idx=load_index(rec);cal=idx['calibration'];cams={}
                for cam in CAMERAS:
                    key='cal_trans/'+extrinsics.get(cam,'')
                    if cam!='master' and key not in cal:continue
                    T=np.eye(4) if cam=='master' else np.asarray(cal[key]['trans'],float)
                    cp=params[f'kinect_cam_params/kinect_{cam}/Color.json']
                    cams[cam]=dict(K=cp['camera_mtx'],distortion=cp['k'],RT=np.linalg.inv(T)[:3].tolist())
                cameras[rec]=cams
            entries={cam:idx['rgb'][str(r['frame'])][cam] for cam in CAMERAS if cam in r['exo_rgb_members']}
            assert all(entries[c][-1]==r['exo_rgb_members'][c] for c in entries)
            ins.append(dict(sample_id=r['case_id'],recording=rec,frame=r['frame'],scene=r['scene'],room=room(r['scene']),
                eye_annotation_master_m=r['eye_master_m'],rgb_entries=entries))
            labels.append(dict(sample_id=r['case_id'],target_master_m=r['gaze_gt_master_m'],source='recorded_distance',
                source_category='both',recorded_surface_gap_m=r['recorded_surface_gap_m']))
            counts[r['scene']]+=1;vc[len(entries)]+=1
    assert len(ins)==54759 and len({x['sample_id'] for x in ins})==len(ins)
    jsonl(OUT/'inputs.jsonl',ins);jsonl(OUT/'labels.jsonl',labels);save(OUT/'cameras.json',cameras)
    result=dict(status='complete',samples=len(ins),per_scene=dict(counts),view_counts=dict(vc),
        source_gt_sha256=digest(GT/'gaze_gt_all.jsonl'),source_protocol_sha256=digest(GT/'protocol.json'),
        inputs_sha256=digest(OUT/'inputs.jsonl'),labels_sha256=digest(OUT/'labels.jsonl'),
        input_policy='exocentric RGB + official calibration + annotated eye only; no ego image, gaze ray, target or recorded distance',
        storage=str(STORE),created_utc=now())
    save(OUT/'indexed.json',result);print('INDEXED',json.dumps(result),flush=True)
    return result

class InputInvalid(ValueError):pass

class Extractor:
    def __init__(self):
        import torch,cv2
        ArchiveReader=gt_source().ArchiveReader
        from cvgte.reconstruction import JointPi3X
        from cvgte.adapters import GaTDirection
        from transformers import AutoModel
        torch.set_num_threads(2);cv2.setNumThreads(1)
        assert torch.cuda.is_available() and torch.cuda.device_count()==1
        self.reader=ArchiveReader();self.cameras=read(OUT/'cameras.json');self.remaps={}
        self.geometry=JointPi3X();self.gat=GaTDirection(ROOT)
        self.sig=AutoModel.from_pretrained(ROOT/'models/siglip2-so400m-patch16-512',torch_dtype=torch.float32,
            local_files_only=True).vision_model.eval().requires_grad_(False).cuda()

    def undistort(self,raw,K,dist,size,key):
        import cv2
        W,H=size;hh,ww=raw.shape[:2];KK=K.copy();KK[0]*=W/ww;KK[1]*=H/hh
        cachekey=(key,W,H,ww,hh)
        if cachekey not in self.remaps:
            self.remaps[cachekey]=cv2.initUndistortRectifyMap(KK,dist,None,KK,(W,H),cv2.CV_32FC1)
        small=cv2.resize(raw,(W,H),interpolation=cv2.INTER_AREA)
        return cv2.remap(small,*self.remaps[cachekey],interpolation=cv2.INTER_LINEAR),KK

    def extract(self,row,preview=False):
        import cv2,torch
        from PIL import Image,ImageDraw
        from cvgte.geometry import project,triangulate,scene_scale
        from cvgte.reconstruction import correspondence_filter,voxel_merge
        from cvgte.surface_sampling import rasterize_depth
        from cvgte.sampling import radial_interval
        from cvgte.direction_lookat import lookat_rotation,GAT_BASIS
        start=time.time();d=raw_dir(row);meta=raw_meta(row)
        if meta.exists():return read(meta)
        eye_ann=np.asarray(row['eye_annotation_master_m'],float)
        present=list(row['rgb_entries']);slot=[CAMERAS.index(c) for c in present]
        if len(present)<3:raise InputInvalid('fewer_than_three_calibrated_RGB_cameras_for_Pi3X_alignment')
        native_images=[];sig_images=[];native_K=[];RT=[];views=[];head_tensors=[];head_ids=[]
        head_uv=np.zeros((5,9,2),np.float32);head_pv=np.zeros((5,9),bool);head_valid=np.zeros(5,bool)
        head_size=np.zeros((5,2),np.float32);eye_pixels=[];eye_K=[];eye_RT=[];preview_ims=[]
        corrected_rays={};raw_sizes=[]
        for j,cam in enumerate(present):
            k=slot[j];c=self.cameras[row['recording']][cam]
            raw=cv2.imdecode(np.frombuffer(self.reader.read('kinect_color.zip',row['rgb_entries'][cam]),np.uint8),cv2.IMREAD_COLOR)
            if raw is None:raise RuntimeError('unreadable RGB '+row['rgb_entries'][cam][-1])
            raw=cv2.cvtColor(raw,cv2.COLOR_BGR2RGB);hh,ww=raw.shape[:2];raw_sizes.append([hh,ww])
            K=np.asarray(c['K'],float);dist=np.asarray(c['distortion'],float);rt=np.asarray(c['RT'],float)
            im,kn=self.undistort(raw,K,dist,(448,336),cam)
            sem,_=self.undistort(raw,K,dist,(512,384),cam)
            native_images.append(im);native_K.append(kn);sig_images.append(sem);RT.append(rt)
            uv,z=project(eye_ann,K,rt)
            valid=z>0 and np.isfinite(uv).all() and 0<=uv[0]<ww and 0<=uv[1]<hh
            box=None
            if valid:
                # Dataset provides a 3D eye, not independently detected 2D eyes. Project it to each
                # undistorted RGB camera and DLT-triangulate those known-eye observations.
                eye_pixels.append(uv);eye_K.append(K);eye_RT.append(rt)
                # No released exocentric head boxes: a documented 30x30 cm camera-facing crop
                # around the known eye, eye at 40% of its height. No gaze target/direction used.
                bw=K[0,0]*.30/z;bh=K[1,1]*.30/z
                box=np.array([uv[0]-.5*bw,uv[1]-.4*bh,uv[0]+.5*bw,uv[1]+.6*bh])
                box[[0,2]]=np.clip(box[[0,2]],0,ww);box[[1,3]]=np.clip(box[[1,3]],0,hh)
                if min(box[2]-box[0],box[3]-box[1])<8:box=None
            if box is not None:
                full,_=self.undistort(raw,K,dist,(ww,hh),cam)
                sample=self.gat.transform({'images':[full],'head_bbox':[box.tolist()]})
                head_tensors.append(sample['images']);head_ids.append(k);head_valid[k]=True
                gx=box[0]+(np.arange(3)+.5)/3*(box[2]-box[0]);gy=box[1]+(np.arange(3)+.5)/3*(box[3]-box[1])
                xx,yy=np.meshgrid(gx,gy);head_uv[k]=np.stack([xx.ravel()/ww,yy.ravel()/hh],-1)
                head_pv[k]=True;head_size[k]=(box[2:]-box[:2])/[ww,hh]
                centre=(box[:2]+box[2:])/2;ray=np.linalg.inv(K)@np.r_[centre,1.]
                corrected_rays[k]=lookat_rotation(ray)
            views.append(dict(camera=cam,slot=k,width=ww,height=hh,head_bbox_undistorted=None if box is None else box.tolist()))
            if preview:
                pic=Image.fromarray(im);draw=ImageDraw.Draw(pic)
                if valid:
                    x,y=uv*[448/ww,336/hh];draw.ellipse((x-3,y-3,x+3,y+3),fill='red')
                if box is not None:draw.rectangle((box*np.array([448/ww,336/hh,448/ww,336/hh])).tolist(),outline='yellow',width=2)
                draw.text((8,8),cam,fill='yellow');preview_ims.append(pic)
        if len(eye_pixels)<2:raise InputInvalid('fewer_than_two_in_frame_annotated_eye_projections')
        if not head_tensors:raise InputInvalid('no_usable_known_eye_head_crop')
        eye,errors=triangulate(eye_pixels,eye_K,eye_RT)
        if np.linalg.norm(eye-eye_ann)>1e-5:raise RuntimeError('known-eye triangulation inconsistent with calibration')
        RT=np.stack(RT);native_K=np.stack(native_K)
        if np.linalg.matrix_rank(np.stack([-x[:,:3].T@x[:,3] for x in RT])-np.mean(np.stack([-x[:,:3].T@x[:,3] for x in RT]),0))<2:
            raise InputInvalid('degenerate_camera_center_alignment')
        scale=scene_scale(eye,RT);poses=np.tile(np.eye(4),(len(RT),1,1));poses[:,:3]=RT;poses=np.linalg.inv(poses)
        with torch.inference_mode():
            raw_gaze=self.gat.model(torch.stack(head_tensors).cuda())['gaze'][:,0].float().cpu().numpy()
            if not np.isfinite(raw_gaze).all() or (np.linalg.norm(raw_gaze,axis=1)<=1e-8).any():raise RuntimeError('nonfinite/zero GaT output')
            sigs=[]
            for im in sig_images:
                tensor=torch.from_numpy(im.copy()).float().permute(2,0,1)[None].cuda()/127.5-1
                features=self.sig(pixel_values=tensor,interpolate_pos_encoding=True).last_hidden_state
                sigs.append(features.reshape(1,24,32,1152).permute(0,3,1,2)[0].half().cpu().numpy())
        geom=self.geometry.infer(np.stack(native_images),native_K,poses)
        alignment=geom['alignment']
        if alignment['camera_center_relative_rms']>.1 or max(alignment['camera_rotation_error_degrees'])>10:
            raise InputInvalid('Pi3X_camera_alignment_out_of_tolerance')
        good=geom['valid']&np.isfinite(geom['points']).all(-1)
        if not good.any():raise InputInvalid('no_valid_Pi3X_points')
        refined,support,consistency=correspondence_filter(geom['points'],good,native_K,poses)
        if not refined.any():raise InputInvalid('no_crossview_consistent_Pi3X_surface')
        interval=radial_interval(eye,geom['points'],good,.03*scale,95)
        cloud,_=voxel_merge(geom['points'][refined],np.zeros((int(refined.sum()),3),np.uint8),scale*.002)
        if len(cloud)>50000:cloud=cloud[np.linspace(0,len(cloud)-1,50000,dtype=int)]
        canonK=native_K.copy();canonK[:,1]*=448/336
        depth,depthvalid=rasterize_depth(geom['points'],good,canonK,poses,448,448)
        if not depthvalid.any():raise InputInvalid('empty_Pi3X_official_camera_depth_raster')
        Kpad=np.tile(np.eye(3,dtype=np.float32),(5,1,1));RTpad=np.zeros((5,3,4),np.float32)
        dep=np.zeros((5,448,448),np.float32);dv=np.zeros((5,448,448),bool)
        semantic=np.zeros((5,1152,24,32),np.float16);direction_views=np.zeros((5,3),np.float32);norms=np.zeros(5,np.float32)
        for j,k in enumerate(slot):Kpad[k]=canonK[j];RTpad[k]=RT[j];dep[k]=depth[j];dv[k]=depthvalid[j];semantic[k]=sigs[j]
        for j,k in enumerate(head_ids):
            raw=raw_gaze[j];norms[k]=np.linalg.norm(raw)
            g=RTpad[k,:,:3].T@corrected_rays[k]@GAT_BASIS@(raw/norms[k]);direction_views[k]=g/np.linalg.norm(g)
        d.mkdir(parents=True,exist_ok=True)
        arrays=dict(K=Kpad,RT=RTpad,image_hw=np.full((5,2),448,np.float32),depth_m=dep,depth_valid=dv,
            eye_xyz=eye.astype(np.float32),scene_scale_m=np.float32(scale),distance_interval_m=interval,
            proposal_cloud=cloud.astype(np.float32),head_uv=head_uv,head_point_valid=head_pv,head_valid=head_valid,
            head_size=head_size,direction_views=direction_views,raw_norms=norms,view_present=np.isin(np.arange(5),slot))
        if not np.isfinite(semantic).all():raise RuntimeError('nonfinite SigLIP2 features')
        tmp=d/'geometry.tmp.npz';np.savez_compressed(tmp,**arrays);tmp.replace(d/'geometry.npz')
        tmp=d/'semantic.tmp.npy'
        with tmp.open('wb') as f:np.save(f,semantic,allow_pickle=False)
        tmp.replace(d/'semantic.npy')
        result=dict(status='ready',sample_id=row['sample_id'],recording=row['recording'],scene=row['scene'],room=row['room'],
            present_cameras=present,head_cameras=[CAMERAS[i] for i in head_ids],raw_norms=norms[head_valid].tolist(),
            eye_triangulation_error_m=float(np.linalg.norm(eye-eye_ann)),eye_reprojection_max_px=float(max(errors)),
            scene_scale_m=float(scale),distance_interval_m=interval.tolist(),proposal_points=len(cloud),
            alignment=alignment,consistency=consistency,views=views,
            geometry_sha256=digest(d/'geometry.npz'),semantic_sha256=digest(d/'semantic.npy'),
            bytes=sum((d/n).stat().st_size for n in ['geometry.npz','semantic.npy']),seconds=time.time()-start)
        save(meta,result)
        if preview and preview_ims:
            canvas=Image.new('RGB',(448*len(preview_ims),336))
            for j,im in enumerate(preview_ims):canvas.paste(im,(448*j,0))
            p=OUT/'pilot'/f'{stem(row["sample_id"])}.jpg';p.parent.mkdir(parents=True,exist_ok=True);canvas.save(p)
        return result

def process(shard=0,shards=RAW_SHARDS,pilot=False):
    inputs=rows(OUT/'inputs.jsonl')
    if pilot:
        picked={}
        for row in inputs:
            if row['scene'] not in picked:picked[row['scene']]=row
        inputs=list(picked.values())
    else:inputs=inputs[shard::shards]
    statusdir=OUT/('pilot' if pilot else 'raw_shards');statusdir.mkdir(parents=True,exist_ok=True)
    save(statusdir/f'allocation_{shard:03}.json',allocation())
    ex=Extractor();records=[];start=time.time()
    for i,row in enumerate(inputs):
        try:
            record=ex.extract(row,preview=pilot)
        except InputInvalid as exc:
            record=dict(status='input_rejected',sample_id=row['sample_id'],recording=row['recording'],scene=row['scene'],room=row['room'],reason=str(exc))
            save(raw_meta(row),record)
        except Exception as exc:
            save(statusdir/f'failure_{shard:03}.json',dict(sample_id=row['sample_id'],error=str(exc),traceback=traceback.format_exc()))
            raise
        records.append(record)
        progress=dict(status='running',done=i+1,total=len(inputs),ready=sum(r['status']=='ready' for r in records),
            rejected=sum(r['status']!='ready' for r in records),seconds=time.time()-start,last=row['sample_id'],updated_utc=now())
        save(statusdir/f'progress_{shard:03}.json',progress)
        if pilot or (i+1)%10==0:print('EXTRACT',json.dumps(progress),flush=True)
    jsonl(statusdir/f'audit_{shard:03}.jsonl',records)
    save(statusdir/f'complete_{shard:03}.json',dict(status='complete',samples=len(records),seconds=time.time()-start))
    if inputs:save(statusdir/f'progress_{shard:03}.json',dict(progress,status='complete'))
    if pilot:
        ready=[r for r in records if r['status']=='ready'];assert ready,'all pilot scenes rejected'
        save(OUT/'pilot/summary.json',dict(status='passed',samples=len(records),ready=len(ready),rejected=len(records)-len(ready),
            mean_seconds=float(np.mean([r['seconds'] for r in ready])),mean_bytes=float(np.mean([r['bytes'] for r in ready])),
            worst_eye_error_m=max(r['eye_triangulation_error_m'] for r in ready),allocation=read(statusdir/f'allocation_{shard:03}.json')))

def finalize():
    inputs=rows(OUT/'inputs.jsonl');audit=[]
    for row in inputs:
        p=raw_meta(row)
        if not p.exists():raise RuntimeError('missing extraction '+row['sample_id'])
        r=read(p);assert r['sample_id']==row['sample_id'];audit.append(r)
    jsonl(OUT/'raw_audit.jsonl',audit)
    counts=collections.Counter(r['status'] for r in audit)
    save(OUT/'raw_prepared.json',dict(status='complete',samples=len(inputs),counts=dict(counts),
        input_sha256=digest(OUT/'inputs.jsonl'),audit_sha256=digest(OUT/'raw_audit.jsonl'),completed_utc=now()))

def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['index','pilot','extract','finalize']);p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=RAW_SHARDS)
    a=p.parse_args()
    if a.stage in ['extract','finalize']:
        from .protocol import verify_raw
        verify_raw()
    if a.stage=='index':index()
    elif a.stage=='pilot':process(pilot=True)
    elif a.stage=='extract':process(a.shard,a.shards)
    else:finalize()
if __name__=='__main__':main()
