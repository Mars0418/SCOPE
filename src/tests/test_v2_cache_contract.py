"""V2 preprocessing isolation: changing released gaze/eye GT cannot affect inputs."""
import copy
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from cvgte.geometry import project
from cvgte.preprocess_v2 import make_cache_v2

class V2CacheContract(unittest.TestCase):
    def test_released_ground_truth_never_changes_v2_shared_cache(self):
        with tempfile.TemporaryDirectory() as folder:
            views=[]
            K=np.array([[100.,0,64],[0,100,64],[0,0,1]])
            eye=np.array([0.,0,3.])
            for i in range(6):
                rt=np.c_[np.eye(3),np.array([(i-2.5)*.15,(-1)**i*.12,0])]
                xy,_=project(eye,K,rt)
                image=Path(folder)/f'{i}.png';Image.new('RGB',(128,128),(60,90,120)).save(image)
                box=[float(xy[0]-10),float(xy[1]-16),float(xy[0]+10),float(xy[1]+24)]
                views.append({'camera':f'Cam{i+1}','K':K.tolist(),'RT':rt.tolist(),'width':128,'height':128,
                    'image':str(image),'distortion':[0,0,0,0,0],'head_bbox_xyxy':box})
            class Eyes:
                def infer(self,full,box,cfg): return {'accepted':False,'reason':'fake_failed_face'}
            class Gaze:
                def infer(self,images,boxes):
                    heat=torch.zeros(1,64,64);heat[0,32,32]=1
                    return {'heatmap':[heat.clone() for _ in images],
                        'inout':[torch.tensor([.9]) for _ in images]},torch.ones(6,16,32,32)
            class Direction:
                def infer(self,images,boxes): return torch.tensor([[0.,0,1.]]*len(images))
            class Geometry:
                def infer(self,images,extrinsics,intrinsics):
                    assert extrinsics.shape==(6,4,4)
                    poses=np.linalg.inv(extrinsics)
                    return [{'depth':np.full((448,448),6.,np.float32),'mask':np.ones((448,448),bool),
                        'pose':poses[i],'K':intrinsics[i]} for i in range(6)]
            config={'image_size':[448,448],'eye_detection':{},'eye_fallback':[.5,.4],
                'gat_opencv_basis':[-1,-1,1],'geometry_alignment':{'maximum_center_relative_rms':.1,
                    'maximum_rotation_error_degrees':10},'head_margin_scene_fraction':.03,
                'radial_percentile':95,'rays_grid':5,'points_per_ray':48,'spread_degrees':12,
                'pseudo_in_threshold':.5,'pseudo_direction_filter_degrees':30}
            row={'sample_id':'fake','views':views,'minimum_two_heads':True}
            networks={'eyes':Eyes(),'gazelle':Gaze(),'gat':Direction(),'geometry':Geometry()}
            a=make_cache_v2(row,networks,config)
            altered=copy.deepcopy(row)
            altered.update(eye_3d=[999,888,-555],target_3d=[99,99,99],gaze_xy_px=[9,9])
            for view in altered['views']:
                view.update(eye=[[999,999],[888,888]],eye_3d=[8,8,8],gaze_xy_px=[123,456],Face_vis=1)
            b=make_cache_v2(altered,networks,config)
            self.assertNotIn('sampled_semantic',a)
            self.assertEqual(a['semantic'].shape,(6,16,32,32))
            np.testing.assert_allclose(a['eye_xyz_m'],eye,atol=1e-5)
            for key in a:
                if np.asarray(a[key]).dtype.kind in {'U','S'}: self.assertEqual(str(a[key]),str(b[key]))
                else: np.testing.assert_allclose(a[key],b[key],equal_nan=True)
            self.assertEqual('head_box_fallback',__import__('json').loads(str(a['eye_details_json']))['method'])

if __name__=='__main__': unittest.main()
