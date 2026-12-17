import copy
import unittest
import numpy as np
import torch
from test_xyz import toy_inputs
from cvgte.model_xyz_geometry import MultiViewGeometryDecoder,geometry_distribution_loss,project_candidates,sample_maps,sample_depth_maps,INPUT_KEYS
from cvgte.xyz_geometry_data import candidates_from_depth

def inputs():
    out=toy_inputs();b,v=out['semantic'].shape[:2]
    candidates=torch.tensor([[0.,0.,0.],[.1,0.,0.],[-.1,0.,0.],[0,.1,0.],[0,0,1.]])[None].expand(b,-1,-1).clone()
    out.update(candidate_xyz=candidates,candidate_surface=torch.zeros(b,5),
        heatmap=torch.rand(b,v,8,8),inout_probability=torch.ones(b,v)*.7,prior_valid=torch.ones(b,v,dtype=torch.bool),
        depth=torch.ones(b,v,8,8)*3,depth_valid=torch.ones(b,v,8,8,dtype=torch.bool),depth_confidence=torch.ones(b,v,8,8))
    return out

def labels():
    return dict(uv=torch.ones(2,3,2)*.5,location_valid=torch.ones(2,3,dtype=torch.bool),
        inout=torch.ones(2,3),inout_valid=torch.ones(2,3,dtype=torch.bool))

class GeometryTests(unittest.TestCase):
    def setUp(self): torch.set_num_threads(2);torch.manual_seed(4)
    def model(self): return MultiViewGeometryDecoder(semantic_dim=8,dimension=32,heads=4,decoder_layers=2,dropout=0.)
    def test_calibrated_projection(self):
        uv,z,valid=project_candidates(inputs()['candidate_xyz'],inputs())
        self.assertAlmostEqual(float(uv[0,1,0,0]),.5,places=5)
        self.assertTrue(valid.all());self.assertTrue((z>0).all())
    def test_deterministic_bilinear_matches_grid_sample(self):
        maps=torch.randn(2,3,7,4,5,requires_grad=True);uv=torch.rand(2,3,9,2)*1.8-.4
        actual=sample_maps(maps,uv)
        expected=sample_maps(maps.detach(),uv)
        torch.testing.assert_close(actual,expected,rtol=2e-5,atol=2e-5)
        actual.sum().backward();self.assertTrue(torch.isfinite(maps.grad).all())
    def test_depth_integer_pixel_center_roundtrip(self):
        from cvgte.sampling import unproject_depth
        inp=toy_inputs();one={k:v[:1,:1] if k not in ('world_origin','world_scale') else v[:1] for k,v in inp.items()}
        y,x=np.mgrid[:128,:128];depth=(2+.001*x+.002*y).astype(np.float32)
        k=one['K'][0,0].numpy().copy();k[:2]*=128/56
        world=unproject_depth(depth,k,one['RT'][0,0].numpy())
        pixels=[(0,0),(64,64),(127,127)]
        points=torch.tensor(np.asarray([world[y,x] for x,y in pixels]),dtype=torch.float32)[None]
        uv,z,_=project_candidates(points,one)
        maps=torch.from_numpy(depth)[None,None,None]
        recovered=sample_depth_maps(maps,uv).squeeze()
        expected=torch.tensor([depth[y,x] for x,y in pixels])
        torch.testing.assert_close(recovered,expected,atol=2e-5,rtol=2e-5)
        validity=sample_depth_maps(torch.ones_like(maps),uv).squeeze()
        torch.testing.assert_close(validity,torch.ones_like(validity),atol=2e-5,rtol=2e-5)
        wrong=sample_maps(maps,uv).squeeze()
        self.assertGreater(float((wrong-expected).abs().max()),.1)
    @unittest.skipUnless(torch.cuda.is_available(),'CUDA regression on scheduled GPU only')
    def test_cuda_deterministic_backward(self):
        old=torch.are_deterministic_algorithms_enabled();torch.use_deterministic_algorithms(True)
        try:
            inp={k:v.cuda() for k,v in inputs().items()};model=self.model().cuda()
            out=model(inp);loss,_=geometry_distribution_loss(out,{k:v.cuda() for k,v in labels().items()});loss.backward()
            self.assertTrue(torch.isfinite(loss))
        finally:torch.use_deterministic_algorithms(old)
    def test_order_missing_view_invariance(self):
        inp=inputs();model=self.model().eval();perm=torch.tensor([2,0,1])
        excluded={'world_origin','world_scale','candidate_xyz','candidate_surface'}
        reordered={k:(v[:,perm] if k not in excluded else v) for k,v in inp.items()}
        with torch.no_grad():a=model(inp);b=model(reordered)
        torch.testing.assert_close(a['gaze_xyz'],b['gaze_xyz'],rtol=2e-5,atol=2e-5)
        torch.testing.assert_close(a['inout_logits'][:,perm],b['inout_logits'],rtol=2e-5,atol=2e-5)
        inp['view_valid'][:,2]=False
        modified=copy.deepcopy(inp);modified['semantic'][:,2]*=1e3;modified['heatmap'][:,2]*=1e3
        with torch.no_grad():a=model(inp);b=model(modified)
        torch.testing.assert_close(a['gaze_xyz'],b['gaze_xyz'],rtol=2e-5,atol=2e-5)
    def test_freezing_and_probability_and_decoder_gradients(self):
        inp=inputs();inp['semantic'].requires_grad_(True);inp['heatmap'].requires_grad_(True)
        model=self.model();out=model(inp);loss,detail=geometry_distribution_loss(out,labels());loss.backward()
        self.assertIsNone(inp['semantic'].grad);self.assertIsNone(inp['heatmap'].grad)
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
        for name in ('feature_projection','geometry_encoder','view_score','score_head','inout_head'):
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in getattr(model,name).parameters()),name)
        torch.testing.assert_close(out['probabilities'].sum(-1),torch.ones(2))
        self.assertEqual(int(detail['spatial_samples']),2)
    def test_invalid_depth_fallback_and_occlusion_finite(self):
        inp=inputs();inp['depth_valid'][:]=False;inp['depth'][:]=float('nan');inp['depth_confidence'][:]=float('nan')
        model=self.model().eval()
        with torch.no_grad():out=model(inp)
        self.assertTrue(torch.isfinite(out['gaze_xyz']).all())
        inp['depth_valid'][:]=True;inp['depth'][:]=.01;inp['depth_confidence'][:]=1
        out=model(inp);loss,_=geometry_distribution_loss(out,labels());loss.backward()
        self.assertTrue(torch.isfinite(loss))
    def test_negative_depth_and_no_valid_location_loss(self):
        inp=inputs();inp['candidate_xyz'][...,2]=-100
        model=self.model();out=model(inp);loss,d=geometry_distribution_loss(out,labels());loss.backward()
        self.assertTrue(torch.isfinite(loss));self.assertGreater(float(d['front']),0)
        lab=labels();lab['location_valid'][:]=False
        loss,d=geometry_distribution_loss(model(inp),lab)
        self.assertEqual(float(d['distribution_ce']),0);self.assertEqual(int(d['spatial_samples']),0)
    def test_candidate_generation_no_gt_fallback(self):
        inp={k:v[0].numpy() for k,v in toy_inputs().items()}
        depth=np.zeros((3,128,128),np.float32);valid=np.zeros_like(depth,bool)
        points,source,audit=candidates_from_depth(inp,depth,valid,'example')
        self.assertEqual(points.shape,(2048,3));self.assertEqual(source.sum(),0)
        self.assertFalse(audit['GT_input']);self.assertTrue(np.isfinite(points).all())
        points2,_,_=candidates_from_depth(inp,depth,valid,'example')
        np.testing.assert_array_equal(points,points2)
        self.assertFalse(any('eye' in k or 'gaze' in k for k in INPUT_KEYS))
    def test_GT_input_rejected_and_all_views_missing_rejected(self):
        inp=inputs();inp['eye_xyz_m']=torch.zeros(2,3)
        with self.assertRaises(ValueError):self.model()(inp)
        del inp['eye_xyz_m'];inp['view_valid'][:]=False
        with self.assertRaises(ValueError):self.model()(inp)

if __name__=='__main__':unittest.main()
