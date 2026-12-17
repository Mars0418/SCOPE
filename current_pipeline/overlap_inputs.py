from parallel_rgb import read_rgb_views
PARALLEL=False
def _undistort(image,K,dist,_none,newK):
    return _MAPS.apply(image,K,dist,newK)
import json
import numpy as np,cv2,torch
from bench import ROOT
from cvgte.preprocess import undistort_pixel
from fast_geometry_roi import UndistortMaps
from head_roi import head_image,gat_input
_MAPS=UndistortMaps()
class Inputs:
    def __init__(self):
        from cvgte.adapters import GaTDirection
        from cvgte.adapters_v2 import RetinaFaceEyes
        self.gat=GaTDirection(ROOT);self.eyes=RetinaFaceEyes(ROOT)
    def read(self,row,t,mode):
        with t.stage('raw_rgb_read_undistort'):
            full=[];square=[];native=[];sig=[];K=[];Kn=[];RT=[];boxes=[];ids=[]
            images=read_rgb_views([v['image'] for v in row['views']]) if PARALLEL else None
            for i,v in enumerate(row['views']):
                rgb=images[i] if PARALLEL else cv2.cvtColor(cv2.imread(v['image']),cv2.COLOR_BGR2RGB);k=np.asarray(v['K'],float);dist=np.asarray(v['distortion'] or [0]*5,float)
                b=v['head_bbox_xyxy'];box=None
                if b is not None:
                    x1,y1,x2,y2=b;corners=undistort_pixel([[x1,y1],[x1,y2],[x2,y1],[x2,y2]],v,k);box=np.r_[corners.min(0),corners.max(0)]
                full.append(head_image(_MAPS,self.gat,rgb,k,dist,box,retina=True));ks=k.copy();ks[0]*=448/v['width'];ks[1]*=448/v['height'];K.append(ks)
                kn=ks.copy();kn[1]*=336/448;Kn.append(kn);RT.append(v['RT'])
                if mode=='self':square.append(_undistort(cv2.resize(rgb,(448,448),interpolation=cv2.INTER_AREA),ks,dist,None,ks))
                if mode=='scope':native.append(_undistort(cv2.resize(rgb,(448,336),interpolation=cv2.INTER_AREA),kn,dist,None,kn))
                sk=k.copy();sk[0]*=512/v['width'];sk[1]*=384/v['height']
                if mode=='scope':sig.append(_undistort(cv2.resize(rgb,(512,384),interpolation=cv2.INTER_AREA),sk,dist,None,sk))
                b=v['head_bbox_xyxy'];box=None
                if b is not None:
                    x1,y1,x2,y2=b;p=undistort_pixel([[x1,y1],[x1,y2],[x2,y1],[x2,y2]],v,k);box=np.r_[p.min(0),p.max(0)];ids.append(i)
                boxes.append(box)
            K=np.asarray(K,np.float32);RT=np.asarray(RT,np.float32);poses=np.tile(np.eye(4),(6,1,1));poses[:,:3]=RT;poses=np.linalg.inv(poses)
        with t.stage('retinaface_eye_triangulation'):
            from cvgte.relaxed_eyes import relaxed_eye
            detections=[self.eyes.infer(full[i],boxes[i],{}) if i in ids else {'accepted':False,'reason':'no_head_box'} for i in range(6)]
            eye,info=relaxed_eye(row,dict(K=K,RT=RT,eye_details_json=json.dumps(dict(detections=detections))),{})
        with t.stage('gat_preprocess_forward'):
            inp=torch.stack([gat_input(self.gat,full[i],boxes[i]) for i in ids]).cuda()
            raw=self.gat.model(inp)['gaze'][:,0].float().cpu().numpy()
        return dict(full=full,square=square,native=np.stack(native) if native else None,sig=sig,K=K,Kn=np.asarray(Kn,np.float32),RT=RT,poses=poses,boxes=boxes,ids=ids,eye=eye,raw=raw,eye_method=info['method'])
