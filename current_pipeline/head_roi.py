"""Undistort only pixels read by frozen head models; preserve their exact crop inputs."""
import numpy as np,torch
from torchvision.ops import box_convert
from torchvision.transforms.v2 import functional as TF

def gat_rect(gat,box):
    sample=gat.transform.transforms[0]({'head_bbox':[np.asarray(box).tolist()]})
    return tuple(int(v) for v in box_convert(sample['head_bbox'],in_fmt='xyxy',out_fmt='xywh').type(torch.int16)[0])

def gat_input(gat,image,box):
    # Original: BboxReshape -> ToImage(full) -> integer crop -> resize.
    # Crop uint8 first, including identical zero padding, then the same tensor resize.
    x,y,w,h=gat_rect(gat,box)
    if w<=0 or h<=0:raise ValueError('empty head crop')
    crop=np.zeros((h,w,3),np.uint8);H,W=image.shape[:2]
    l,r=max(x,0),min(x+w,W);t,b=max(y,0),min(y+h,H)
    if l<r and t<b:crop[t-y:b-y,l-x:r-x]=image[t:b,l:r]
    tensor=TF.to_dtype(TF.to_image(crop),dtype=torch.uint8,scale=True)
    tensor=TF.resize(tensor,[224,224],antialias=True)
    sample={'images':[tensor]}
    for transform in gat.transform.transforms[3:]:sample=transform(sample)
    return sample['images']

def head_image(maps,gat,image,K,dist,box,retina=False):
    output=np.zeros(image.shape,np.uint8)
    if box is None:return output
    x,y,w,h=gat_rect(gat,box);left,top,right,bottom=x,y,x+w,y+h
    if retina:
        x1,y1,x2,y2=np.asarray(box,float);pad=.25*max(x2-x1,y2-y1)
        left=min(left,int(x1-pad));top=min(top,int(y1-pad));right=max(right,int(x2+pad)+1);bottom=max(bottom,int(y2+pad)+1)
    H,W=image.shape[:2];left=max(0,left-2);top=max(0,top-2);right=min(W,right+2);bottom=min(H,bottom+2)
    if left<right and top<bottom:output[top:bottom,left:right]=maps.apply_roi(image,K,dist,(left,top,right,bottom))
    return output
