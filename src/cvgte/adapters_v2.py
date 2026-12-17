"""Frozen offline RetinaFace-R50 and calibrated MapAnything adapters."""
import json
from pathlib import Path
import sys
import numpy as np
from .eyes import frontal_quality

def v2_assets(root):
    report=json.loads((Path(root)/'outputs/assets/manifest_v2.json').read_text())
    if any(a['status']!='ready' for a in report['assets'].values()):
        raise RuntimeError('v2 assets not verified ready')
    return {k:Path(v['path']) for k,v in report['assets'].items()}

class RetinaFaceEyes:
    def __init__(self,root,device='cuda'):
        import torch
        from facexlib.detection.retinaface import RetinaFace
        self.model=RetinaFace(network_name='resnet50',half=False,device=torch.device(device))
        state=torch.load(v2_assets(root)['retinaface'],map_location='cpu',weights_only=True)
        state={k.removeprefix('module.'):v for k,v in state.items()}
        self.model.load_state_dict(state,strict=True)
        self.model.requires_grad_(False).eval()

    def infer(self,full_rgb,head_box,config):
        import cv2
        import torch
        from PIL import Image
        h,w=full_rgb.shape[:2]
        x1,y1,x2,y2=np.asarray(head_box,float)
        pad=.25*max(x2-x1,y2-y1)
        x0,y0=max(int(x1-pad),0),max(int(y1-pad),0)
        xa,ya=min(int(x2+pad)+1,w),min(int(y2+pad)+1,h)
        crop=full_rgb[y0:ya,x0:xa]
        if crop.size==0: return {'accepted':False,'reason':'empty_head_crop'}
        factor=512./max(crop.shape[:2])
        crop=cv2.resize(crop,None,fx=factor,fy=factor,interpolation=cv2.INTER_LINEAR)
        with torch.inference_mode():
            faces=self.model.detect_faces(Image.fromarray(crop),
                conf_threshold=config.get('confidence_threshold',.9),use_origin_size=True)
        candidates=[]
        for row in faces:
            box=row[:4]/factor+np.array([x0,y0,x0,y0])
            p=row[5:].reshape(5,2)/factor+np.array([x0,y0])
            center=p[:2].mean(0)
            if not (x1<=center[0]<=x2 and y1<=center[1]<=y2): continue
            inter=np.maximum(np.minimum(box[2:],head_box[2:])-np.maximum(box[:2],head_box[:2]),0).prod()
            area=np.maximum(box[2:]-box[:2],0).prod()
            head_area=(x2-x1)*(y2-y1)
            iou=float(inter/max(area+head_area-inter,1))
            candidates.append((iou,float(row[4]),p,box))
        if not candidates: return {'accepted':False,'reason':'no_face_associated_with_head'}
        _,score,p,box=max(candidates,key=lambda x:(x[0],x[1]))
        accepted,reason=frontal_quality(p,box,config)
        return {'accepted':accepted,'reason':reason,'confidence':score,
                'landmarks_full_undistorted':p.tolist(),'face_box':box.tolist()}

class MapAnythingGeometry:
    def __init__(self,root,device='cuda'):
        import torch
        root=Path(root);vendor=root/'src/vendor'
        sys.path.insert(0,str(vendor/'map-anything'))
        from mapanything.models import MapAnything
        original=torch.hub.load
        def local(repository,model,*args,**kwargs):
            if 'dinov2' in repository:
                if kwargs.get('pretrained',False): raise RuntimeError('implicit encoder checkpoint fetch blocked')
                kwargs.update(source='local',pretrained=False)
                return original(str(vendor/'dinov2'),model,*args,**kwargs)
            raise RuntimeError('unexpected implicit torch.hub download')
        torch.hub.load=local
        try:
            self.model=MapAnything.from_pretrained(str(v2_assets(root)['mapanything'].parent),local_files_only=True)
        finally:
            torch.hub.load=original
        self.model.requires_grad_(False).eval().to(device)
        self.device=device

    def infer(self,images,extrinsics,intrinsics):
        import torch
        from mapanything.utils.image import preprocess_inputs
        poses=np.linalg.inv(extrinsics).astype(np.float32)
        inputs=[{'img':im,'intrinsics':intrinsics[i],
                 'camera_poses':poses[i],
                 'is_metric_scale':False} for i,im in enumerate(images)]
        views=preprocess_inputs(inputs,resize_mode='square',size=448,verbose=False)
        with torch.inference_mode():
            predictions=self.model.infer(views,memory_efficient_inference=True,minibatch_size=1,
                use_amp=True,amp_dtype='bf16',apply_mask=True,mask_edges=True,
                apply_confidence_mask=True,confidence_percentile=10,
                ignore_calibration_inputs=False,ignore_pose_inputs=False,
                ignore_pose_scale_inputs=True)
        def array(value): return value.detach().float().cpu().numpy()[0]
        return [{'depth':array(p['depth_z']).squeeze(-1),
                 'mask':array(p['mask']).squeeze(-1).astype(bool),
                 'K':array(p['intrinsics']),'pose':array(p['camera_poses']),
                 'confidence':array(p['conf'])} for p in predictions]
