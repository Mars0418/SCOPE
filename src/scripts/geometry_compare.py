"""Four fixed MVGT moments x three joint geometry models x two person-mask settings."""
import argparse,hashlib,json,os,sys,time,traceback
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw
from cvgte.reconstruction import NativeMapAnything,JointDA3,JointPi3X,correspondence_filter,voxel_merge,write_ply
ROOT=Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project')
OUT=ROOT/'outputs/geometry_compare_4scenes'
MODELS={'mapanything':NativeMapAnything,'da3':JointDA3,'pi3x':JointPi3X}
def write_json(path,value):
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(value,indent=2,ensure_ascii=False));temp.replace(path)
def plan():
    return json.loads((OUT/'plan.json').read_text())
def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'plan.json').exists():print('EXISTING_PLAN',OUT/'plan.json');return
    rows=[json.loads(x) for x in (ROOT/'outputs/mvgt_preprocessed_full_v2/manifest.jsonl').read_text().splitlines()]
    selected=[]
    for scene in ['Commons','Kitchen','Lab','Shop']:
        eligible=[r for r in rows if r['scene']==scene]
        if scene=='Kitchen':row=next(r for r in eligible if r['sample_id']=='Kitchen/07_12_01/0016')
        else:
            maximum=max(sum(v['head_bbox_xyxy'] is not None for v in r['views']) for r in eligible)
            best=sorted([r for r in eligible if sum(v['head_bbox_xyxy'] is not None for v in r['views'])==maximum],key=lambda r:r['sample_id'])
            row=best[len(best)//2]
        directory=OUT/'inputs'/scene;directory.mkdir(parents=True,exist_ok=True)
        images,K,RT=[],[],[]
        for view in row['views']:
            raw=cv2.cvtColor(cv2.imread(view['image']),cv2.COLOR_BGR2RGB)
            h,w=336,448
            k=np.asarray(view['K'],float).copy();k[0]*=w/view['width'];k[1]*=h/view['height']
            dist=np.asarray(view['distortion'],float)
            small=cv2.resize(raw,(w,h),interpolation=cv2.INTER_AREA)
            rgb=cv2.undistort(small,k,dist,None,k)
            Image.fromarray(rgb).save(directory/(view['camera']+'.png'))
            images.append(rgb);K.append(k);RT.append(view['RT'])
        poses=np.tile(np.eye(4),(6,1,1));poses[:,:3]=np.asarray(RT);poses=np.linalg.inv(poses)
        np.savez_compressed(directory/'input.npz',images=np.array(images),K=np.array(K),poses=poses)
        selected.append(dict(scene=scene,sample_id=row['sample_id'],source_views=row['views'],
            input_path=str(directory/'input.npz'),head_box_views=sum(v['head_bbox_xyxy'] is not None for v in row['views'])))
    write_json(OUT/'plan.json',dict(status='prepared',cases=selected,models=list(MODELS),
        conditions=['original','sam3_person_mask'],expected_results=24,
        image_size=[448,336],camera_convention='OpenCV camera-to-world',
        coordinate_unit='raw_calibration_unit',units_verified=False,
        selection='Kitchen reuses 0016; other scenes choose middle ID among maximal head-box view coverage, without gaze error ranking',
        masking='SAM3 person prompt union; dilation 2 pixels; constant neutral RGB127 before inference; exclude masked output points',
        input_gt_policy='calibration and image only; gaze/eye GT not used',
        filtering='native validity + support in >=1 other camera within 3 percent depth/distance; retain full native PLY alongside filtered PLY'))
    print(json.dumps(selected,ensure_ascii=False),flush=True)

def masks(checkpoint):
    import torch
    sys.path.insert(0,str(ROOT/'src/vendor/sam3'))
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    model=build_sam3_image_model(checkpoint_path=checkpoint,load_from_HF=False)
    processor=Sam3Processor(model,confidence_threshold=.5)
    for case in plan()['cases']:
        directory=OUT/'inputs'/case['scene']
        if (directory/'sam3_masks.npz').exists():continue
        with np.load(case['input_path']) as a:images=a['images'].copy()
        masks_raw=[];masks_dilated=[];details=[]
        for i,image in enumerate(images):
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                state=processor.set_image(Image.fromarray(image))
                prediction=processor.set_text_prompt(state=state,prompt='person')
            instance=prediction['masks'].detach().cpu().numpy()
            scores=prediction['scores'].detach().float().cpu().numpy()
            m=np.any(instance.reshape(-1,*image.shape[:2])>.5,axis=0) if len(instance) else np.zeros(image.shape[:2],bool)
            dil=cv2.dilate(m.astype(np.uint8),np.ones((5,5),np.uint8)).astype(bool)
            masks_raw.append(m);masks_dilated.append(dil)
            changed=image.copy();changed[dil]=127
            Image.fromarray(changed).save(directory/f'Cam{i+1}_person_masked.png')
            overlay=image.copy();overlay[dil]=(overlay[dil]*.45+np.array([255,50,50])*.55).astype(np.uint8)
            Image.fromarray(overlay).save(directory/f'Cam{i+1}_sam3_overlay.png')
            Image.fromarray((m.astype(np.uint8)*255)).save(directory/f'Cam{i+1}_sam3_mask.png')
            details.append(dict(camera=f'Cam{i+1}',instances=len(instance),scores=scores.tolist(),raw_pixels=int(m.sum()),dilated_pixels=int(dil.sum())))
        np.savez_compressed(directory/'sam3_masks.npz',raw=np.array(masks_raw),dilated=np.array(masks_dilated))
        write_json(directory/'sam3_details.json',dict(checkpoint=checkpoint,prompt='person',threshold=.5,views=details))
        print('SAM3_READY',case['scene'],flush=True)

def run(model_name,condition):
    import torch
    torch.manual_seed(42);np.random.seed(42)
    torch.backends.cuda.matmul.allow_tf32=False
    model=MODELS[model_name]()
    failures=[]
    for case in plan()['cases']:
        directory=OUT/'results'/case['scene']/model_name/condition;directory.mkdir(parents=True,exist_ok=True)
        if (directory/'metrics.json').exists() and json.loads((directory/'metrics.json').read_text()).get('status')=='complete':
            print('RESUMED',case['scene'],model_name,condition,flush=True);continue
        started=time.time()
        try:
            with np.load(case['input_path']) as a:
                images=a['images'].copy();K=a['K'].copy();poses=a['poses'].copy()
            input_images=images.copy();foreground=np.zeros(images.shape[:3],bool)
            if condition=='sam3_person_mask':
                path=OUT/'inputs'/case['scene']/'sam3_masks.npz'
                if not path.exists():raise RuntimeError('SAM3_mask_not_available')
                with np.load(path) as a:foreground=a['dilated'].copy()
                input_images[foreground]=127
            torch.cuda.reset_peak_memory_stats()
            result=model.infer(input_images,K,poses)
            points=result['points'];valid=result['valid'].astype(bool)&np.isfinite(points).all(-1)
            h,w=valid.shape[1:]
            if (h,w)!=images.shape[1:3]:
                images=np.stack([cv2.resize(im,(w,h)) for im in images])
                foreground=np.stack([cv2.resize(m.astype(np.uint8),(w,h),interpolation=cv2.INTER_NEAREST).astype(bool) for m in foreground])
            valid &= ~foreground
            # Use known calibration resized to actual output size, keeping model point maps intact.
            officialK=K.copy();officialK[:,0]*=w/input_images.shape[2];officialK[:,1]*=h/input_images.shape[1]
            filtered,support,consistency=correspondence_filter(points,valid,officialK,poses)
            centers=poses[:,:3,3]
            baseline=float(np.sqrt(np.mean(np.sum((centers-centers.mean(0))**2,axis=1))))
            voxel_size=baseline*.002
            merged,colors=voxel_merge(points[filtered],images[filtered],voxel_size)
            write_ply(directory/'native_valid.ply',points[valid],images[valid])
            write_ply(directory/'consistent_voxel.ply',merged,colors)
            if model_name=='mapanything':
                from cvgte.sampling import unproject_depth
                old=np.stack([unproject_depth(result['depth'][i],result['K'][i],np.linalg.inv(poses)[i,:3]) for i in range(6)])
                write_ply(directory/'legacy_depth_only.ply',old[valid],images[valid])
            np.savez_compressed(directory/'geometry.npz',points=points,native_points=result['native_points'],
                valid=valid,filtered=filtered,support=support,rgb=images,K=officialK,predicted_K=result['K'],poses=poses,
                predicted_poses=result['predicted_poses'],depth=result['depth'],foreground=foreground,
                confidence=result['confidence'])
            metrics=dict(status='complete',scene=case['scene'],sample_id=case['sample_id'],
                model=model_name,condition=condition,seconds=time.time()-started,
                peak_gpu_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                geometry_kind=result['geometry_kind'],alignment=result['alignment'],
                native_valid_by_camera=valid.sum(axis=(1,2)).tolist(),filtered_by_camera=filtered.sum(axis=(1,2)).tolist(),
                voxel_points=len(merged),voxel_size_raw_unit=voxel_size,consistency=consistency,
                diagnostics=result['diagnostics'],person_pixels_by_camera=foreground.sum(axis=(1,2)).tolist(),
                coordinate_unit='raw_calibration_unit',units_verified=False)
            write_json(directory/'metrics.json',metrics);print(json.dumps(metrics),flush=True)
            del result,points;torch.cuda.empty_cache()
        except Exception as e:
            failure=dict(status='failed',scene=case['scene'],model=model_name,condition=condition,
                error=str(e),traceback=traceback.format_exc())
            write_json(directory/'failure.json',failure);failures.append(failure)
            print(json.dumps(failure),flush=True);torch.cuda.empty_cache()
    if failures:raise SystemExit(2)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['prepare','sam3','run'])
    parser.add_argument('--model',choices=list(MODELS))
    parser.add_argument('--condition',choices=['original','sam3_person_mask'],default='original')
    parser.add_argument('--sam3-checkpoint')
    args=parser.parse_args()
    if args.stage=='prepare':prepare()
    elif args.stage=='sam3':masks(args.sam3_checkpoint)
    else:run(args.model,args.condition)
