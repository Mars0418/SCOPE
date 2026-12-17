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
from mvgt_pixels_fast import ViewPreparation
class Inputs:
    def __init__(self):
        from cvgte.adapters import GaTDirection
        from cvgte.adapters_v2 import RetinaFaceEyes
        self.preparation=ViewPreparation()
        self.gat=GaTDirection(ROOT);self.eyes=RetinaFaceEyes(ROOT)
    def read(self,row,t,mode):
        with t.stage('raw_rgb_read_undistort'):
            parts=self.preparation.pool.map(self.preparation.one,((i,v,self.gat) for i,v in enumerate(row['views'])))
            full,boxes,K,Kn,RT,native,sig=map(list,zip(*parts))
            ids=[i for i,box in enumerate(boxes) if box is not None]
            square=[]
            K=np.asarray(K,np.float32);RT=np.asarray(RT,np.float32);poses=np.tile(np.eye(4),(6,1,1));poses[:,:3]=RT;poses=np.linalg.inv(poses)
        with t.stage('retinaface_eye_triangulation'):
            from cvgte.relaxed_eyes import relaxed_eye
            detections=[self.eyes.infer(full[i],boxes[i],{}) if i in ids else {'accepted':False,'reason':'no_head_box'} for i in range(6)]
            eye,info=relaxed_eye(row,dict(K=K,RT=RT,eye_details_json=json.dumps(dict(detections=detections))),{})
        with t.stage('gat_preprocess_forward'):
            inp=torch.stack([gat_input(self.gat,full[i],boxes[i]) for i in ids]).cuda()
            raw=self.gat.model(inp)['gaze'][:,0].float().cpu().numpy()
        return dict(full=full,square=square,native=np.stack(native) if native else None,sig=sig,K=K,Kn=np.asarray(Kn,np.float32),RT=RT,poses=poses,boxes=boxes,ids=ids,eye=eye,raw=raw,eye_method=info['method'])
