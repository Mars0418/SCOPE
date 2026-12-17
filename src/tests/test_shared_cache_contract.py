"""CPU fake-foundation check of the complete shared-cache contract."""
import copy
import tempfile
from pathlib import Path
import unittest
from types import SimpleNamespace
import numpy as np
from PIL import Image
from cvgte.geometry import project
from cvgte.preprocess import make_cache

class SharedCacheContractTests(unittest.TestCase):
    def test_labels_never_change_shared_inputs_and_da3_uses_homogeneous_pose(self):
        import torch
        with tempfile.TemporaryDirectory() as temporary:
            views=[]
            K=np.array([[100.,0,64],[0,100,64],[0,0,1]])
            eye=np.array([0.,0.,3.])
            for i in range(6):
                RT=np.c_[np.eye(3),np.array([(i-2.5)*.2,0,0])]
                pixel,_=project(eye,K,RT)
                image=Path(temporary)/f'{i}.png';Image.new('RGB',(128,128),(60,120,80)).save(image)
                box=[float(pixel[0]-10),float(pixel[1]-16),float(pixel[0]+10),float(pixel[1]+24)]
                views.append({'camera':f'Cam{i+1}','image':str(image),'width':128,'height':128,
                              'K':K.tolist(),'RT':RT.tolist(),'distortion':[0,0,0,0,0],'head_bbox_xyxy':box})
            class Gaze:
                def infer(self,images,boxes):
                    heat=torch.zeros((1,64,64));heat[0,32,32]=1
                    return {'heatmap':[heat.clone() for _ in images],'inout':[torch.tensor([.9]) for _ in images]},torch.ones((6,1024,32,32))
            class Direction:
                def infer(self,images,boxes):return torch.tensor([[0.,0.,1.]]*len(images))
            class Depth:
                def infer(self,images,extrinsics,intrinsics):
                    if extrinsics.shape!=(6,4,4):raise ValueError('DA3 expects homogeneous pose')
                    depth=np.full((6,448,448),6.,np.float32)
                    for i in range(6):
                        xy,_=project(eye,intrinsics[i],extrinsics[i,:3])
                        x,y=np.round(xy).astype(int);depth[i,y,x]=3
                    return SimpleNamespace(depth=depth,intrinsics=intrinsics)
            config={'image_size':[448,448],'eye_fallback':[.5,.4],'gat_opencv_basis':[-1,-1,1],
                    'far_surface_percentile':99.5,'head_margin_m':0.,'head_margin_scene_fraction':.03,
                    'rays_grid':5,'points_per_ray':48,'spread_degrees':12.,
                    'pseudo_in_threshold':.5,'pseudo_direction_filter_degrees':30.}
            row={'views':views,'minimum_two_heads':True}
            networks={'gazelle':Gaze(),'gat':Direction(),'da3':Depth()}
            value=make_cache(row,networks,config)
            injected=copy.deepcopy(row)
            injected.update(gaze_xy_px=[-999,999],eye_3d=[999,999,999],target_3d=[1,2,3])
            again=make_cache(injected,networks,config)
            self.assertEqual(value['sampled_semantic'].shape,(6,1200,1024))
            self.assertEqual(value['query_xyz_m'].shape,(1200,3))
            self.assertTrue(value['valid'].any())
            for name in value:
                np.testing.assert_allclose(value[name],again[name],equal_nan=True)
            np.testing.assert_allclose(value['eye_xyz_m'],eye,atol=1e-5)

if __name__=='__main__':unittest.main()
