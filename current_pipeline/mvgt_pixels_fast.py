"""Keep global crop coordinates while storing only pixels used by the two head networks."""
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
from head_roi import gat_rect
from fast_geometry_roi import UndistortMaps
from cvgte.preprocess import undistort_pixel

class HeadPixels:
    def __init__(self, image_shape, left, top, pixels):
        self.shape = image_shape
        self.left, self.top, self.pixels = left, top, pixels

    def __getitem__(self, slices):
        y,x = slices
        t,b,ys = y.indices(self.shape[0])
        l,r,xs = x.indices(self.shape[1])
        if r<=l or b<=t:
            return np.empty((max(0,b-t),max(0,r-l),3),np.uint8)
        if ys!=1 or xs!=1 or l<self.left or t<self.top or r>self.left+self.pixels.shape[1] or b>self.top+self.pixels.shape[0]:
            raise ValueError("Head crop outside corrected region")
        return self.pixels[t-self.top:b-self.top,l-self.left:r-self.left]

class ViewPreparation:
    def __init__(self):
        self.pool = ThreadPoolExecutor(max_workers=4,thread_name_prefix="scope-view")
        self.maps = [UndistortMaps(max_bytes=128*2**20) for _ in range(6)]

    def one(self,args):
        slot,view,gat = args
        maps = self.maps[slot]
        bgr = cv2.imread(view['image'])
        if bgr is None:
            raise OSError(view['image'])
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        k = np.asarray(view['K'],float)
        dist = np.asarray(view['distortion'] or [0]*5,float)
        box = head = None
        if view['head_bbox_xyxy'] is not None:
            x1,y1,x2,y2 = view['head_bbox_xyxy']
            corners = undistort_pixel([[x1,y1],[x1,y2],[x2,y1],[x2,y2]],view,k)
            box = np.r_[corners.min(0),corners.max(0)]
            x,y,w,h = gat_rect(gat,box)
            x1,y1,x2,y2 = box
            pad = .25*max(x2-x1,y2-y1)
            H,W = rgb.shape[:2]
            left = max(0,min(x,int(x1-pad))-2)
            top = max(0,min(y,int(y1-pad))-2)
            right = min(W,max(x+w,int(x2+pad)+1)+2)
            bottom = min(H,max(y+h,int(y2+pad)+1)+2)
            pixels = maps.apply_roi(rgb,k,dist,(left,top,right,bottom)) if left<right and top<bottom else np.empty((0,0,3),np.uint8)
            head = HeadPixels(rgb.shape,left,top,pixels)
        ks=k.copy();ks[0]*=448/view['width'];ks[1]*=448/view['height']
        kn=ks.copy();kn[1]*=336/448
        sk=k.copy();sk[0]*=512/view['width'];sk[1]*=384/view['height']
        native=maps.apply(cv2.resize(rgb,(448,336),interpolation=cv2.INTER_AREA),kn,dist)
        sig=maps.apply(cv2.resize(rgb,(512,384),interpolation=cv2.INTER_AREA),sk,dist)
        return head,box,ks,kn,view['RT'],native,sig
