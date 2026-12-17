import copy
import unittest
import numpy as np
import torch

from cvgte.model_xyz import (MultiViewXYZDecoder, direct_xyz_loss, geometry_tokens,
                              normalized_projection, INPUT_KEYS)
from cvgte.xyz_data import camera_normalization, canonical_inputs, FrozenDINO


def toy_inputs():
    b, v = 2, 3
    RT = torch.zeros(b, v, 3, 4)
    RT[..., :3] = torch.eye(3)
    RT[:, :, 0, 3] = torch.tensor([1., 0., -1.])
    RT[:, :, 2, 3] = 3.
    origins, scales = zip(*(camera_normalization(r.numpy(), np.ones(v,bool)) for r in RT))
    return dict(semantic=torch.randn(b,v,8,4,4), head_bbox=torch.tensor([.2,.2,.8,.8]).expand(b,v,4).clone(),
        head_valid=torch.ones(b,v,dtype=torch.bool), view_valid=torch.ones(b,v,dtype=torch.bool),
        K=torch.tensor([[32.,0,28],[0,32,28],[0,0,1]]).expand(b,v,3,3).clone(), RT=RT,
        image_hw=torch.full((b,v,2),56.), world_origin=torch.tensor(np.asarray(origins)),
        world_scale=torch.tensor(np.asarray(scales)))


class XYZTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2); torch.manual_seed(7)

    def model(self):
        return MultiViewXYZDecoder(semantic_dim=8,dimension=32,heads=4,local_layers=2,decoder_layers=3,dropout=0.)

    def test_patch_direction_and_world_center(self):
        inputs=toy_inputs()
        pg,hg,xy,hxy=geometry_tokens(inputs,1,1)
        torch.testing.assert_close(pg[...,3:],torch.tensor([0.,0.,1.]).expand_as(pg[...,3:]))
        self.assertTrue(torch.allclose(xy,torch.full_like(xy,.5)))
        inputs['RT'][..., :3]=torch.tensor([[0.,0.,1.],[0,1,0],[-1,0,0]])
        pg,*_=geometry_tokens(inputs,1,1)
        torch.testing.assert_close(pg[...,3:],torch.tensor([-1.,0.,0.]).expand_as(pg[...,3:]))

    def test_projection_and_normalization_round_trip(self):
        inputs=toy_inputs()
        xyz=torch.tensor([[0.,0.,0.],[0.,0.,0.]])
        uv,z=normalized_projection(xyz,inputs)
        self.assertAlmostEqual(float(uv[0,1,0]),.5,places=5)
        self.assertAlmostEqual(float(uv[0,0,0]),.5+32/3/56,places=5)
        normalized=(xyz-inputs['world_origin'])/inputs['world_scale'][:,None]
        restored=inputs['world_origin']+inputs['world_scale'][:,None]*normalized
        torch.testing.assert_close(restored,xyz)

    def test_direct_shapes_permutation_and_missing_views(self):
        inputs=toy_inputs(); model=self.model().eval()
        with torch.no_grad():
            first=model(inputs)
            permutation=torch.tensor([2,0,1])
            reordered={k:(v[:,permutation] if k not in ('world_origin','world_scale') else v) for k,v in inputs.items()}
            second=model(reordered)
        torch.testing.assert_close(first['gaze_xyz'],second['gaze_xyz'],atol=2e-5,rtol=2e-5)
        torch.testing.assert_close(first['inout_logits'][:,permutation],second['inout_logits'],atol=2e-5,rtol=2e-5)
        inputs['view_valid'][:,2]=False;inputs['head_valid'][:,1]=False
        with torch.no_grad():
            first=model(inputs)
            changed=copy.deepcopy(inputs);changed['semantic'][:,2]*=100
            second=model(changed)
        torch.testing.assert_close(first['gaze_xyz'],second['gaze_xyz'],atol=2e-5,rtol=2e-5)
        self.assertTrue(torch.isfinite(first['gaze_xyz']).all())

    def test_decoder_gradients_and_frozen_features(self):
        inputs=toy_inputs();inputs['semantic'].requires_grad_(True);model=self.model()
        out=model(inputs)
        labels=dict(uv=torch.full((2,3,2),.5),location_valid=torch.ones(2,3,dtype=torch.bool),
                    inout=torch.ones(2,3),inout_valid=torch.ones(2,3,dtype=torch.bool))
        loss,_=direct_xyz_loss(out,labels);loss.backward()
        self.assertIsNone(inputs['semantic'].grad)
        for name in ('feature_projection','geometry_encoder','box_encoder','xyz_head','inout_head'):
            module=getattr(model,name)
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in module.parameters()),name)
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
        dummy=FrozenDINO.__new__(FrozenDINO);torch.nn.Module.__init__(dummy);dummy.model=torch.nn.Linear(8,8)
        dummy.requires_grad_(False).eval()
        self.assertFalse(any(p.requires_grad for p in dummy.parameters()))

    def test_out_of_frame_and_negative_depth_remain_supervised(self):
        inputs=toy_inputs()
        xyz=torch.tensor([[100.,0.,-100.],[100.,0.,-100.]],requires_grad=True)
        uv,z=normalized_projection(xyz,inputs)
        pred=dict(gaze_xyz=xyz,reprojected_uv=uv,normalized_camera_z=z,inout_logits=torch.zeros(2,3,requires_grad=True))
        labels=dict(uv=torch.full((2,3,2),.5),location_valid=torch.ones(2,3,dtype=torch.bool),
                    inout=torch.zeros(2,3),inout_valid=torch.ones(2,3,dtype=torch.bool))
        loss,detail=direct_xyz_loss(pred,labels);loss.backward()
        self.assertEqual(int(detail['spatial_samples']),2)
        self.assertGreater(float(detail['localization']),0);self.assertGreater(float(detail['front']),0)
        self.assertTrue(torch.isfinite(loss));self.assertTrue(torch.isfinite(xyz.grad).all())

    def test_empty_location_mask_bce_still_trains(self):
        inputs=toy_inputs();out=self.model()(inputs)
        labels=dict(uv=torch.zeros(2,3,2),location_valid=torch.zeros(2,3,dtype=torch.bool),
                    inout=torch.zeros(2,3),inout_valid=torch.ones(2,3,dtype=torch.bool))
        loss,detail=direct_xyz_loss(out,labels)
        self.assertEqual(int(detail['spatial_samples']),0)
        self.assertEqual(int(detail['supervised_samples']),2)
        loss.backward();self.assertTrue(torch.isfinite(loss))

    def test_head_bbox_canonicalization_and_input_allowlist(self):
        views=[]
        for i in range(6):
            views.append(dict(camera='Cam'+str(i+1),width=100,height=100,K=[[100,0,50],[0,100,50],[0,0,1]],
                RT=[[1,0,0,i],[0,1,0,0],[0,0,1,0]],distortion=[],
                head_bbox_xyxy=[10,20,30,40] if i else None))
        inputs=canonical_inputs(dict(views=views),448)
        np.testing.assert_allclose(inputs['head_bbox'][1],[.1,.2,.3,.4],atol=1e-6)
        self.assertFalse(inputs['head_valid'][0])
        self.assertEqual(set(inputs),set(INPUT_KEYS)-{'semantic'})
        self.assertFalse(any(word in key for key in INPUT_KEYS for word in ('gaze','eye','depth','query')))


if __name__=='__main__':
    unittest.main()
