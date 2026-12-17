import unittest
from unittest.mock import patch
import numpy as np
import torch
from cvgte.uniform_decode import gt2d_distribution,gt2d_loss,select_xyz,decode_prediction,projected_heatmap
from cvgte.model import RayMarchingDecoder,camera_project
from cvgte.sampling import generate_queries
from cvgte.surface_sampling import queries

class UniformContractTests(unittest.TestCase):
    def prediction(self):
        uv=torch.tensor([[[[.2,.3],[.6,.3],[.8,.3]],[[.2,.3],[.6,.3],[.8,.3]]]])
        p=torch.tensor([[.3,.4,.3]])
        return {"uv":uv,"valid":torch.ones(1,2,3,dtype=torch.bool),
            "delta":torch.zeros(1,2,3),"log_probabilities":p.log(),
            "inout_probability":torch.tensor([[.7,.2]])}
    def labels(self):
        return {"uv":torch.tensor([[[.2,.3],[.6,.3]]]),
            "location_valid":torch.tensor([[True,False]]),
            "inout":torch.tensor([[1.,0.]]),"inout_valid":torch.tensor([[True,True]])}
    def test_supervision_independent_of_depth(self):
        p=self.prediction();a,_=gt2d_distribution(p,self.labels())
        p["delta"]=torch.randn_like(p["delta"])*100
        b,_=gt2d_distribution(p,self.labels())
        torch.testing.assert_close(a,b);self.assertEqual(int(a.argmax()),0)
        self.assertAlmostEqual(float(a.sum()),1.,places=6)
    def test_invalid_gt_view_does_not_change_target(self):
        p=self.prediction();lab=self.labels();a,_=gt2d_distribution(p,lab)
        lab["uv"][0,1]=torch.tensor([999.,999.]);b,_=gt2d_distribution(p,lab)
        torch.testing.assert_close(a,b)
    def test_zero_location_and_no_inout_is_finite(self):
        p=self.prediction();lab=self.labels()
        lab["location_valid"].zero_();lab["inout_valid"].zero_()
        loss,_=gt2d_loss(p,lab);self.assertTrue(torch.isfinite(loss));self.assertEqual(float(loss),0.)
    def test_multimodal_outputs_and_one_point_neighbourhood(self):
        x=torch.tensor([[[0.,0.,0.],[10.,0.,0.],[11.,0.,0.]]]);p=torch.tensor([[.51,.25,.24]]);s=torch.tensor([1.])
        mean,_=select_xyz(x,p,s,"global_mean")
        peak,_=select_xyz(x,p,s,"argmax")
        local,d=select_xyz(x,p,s,"local_mean",.01)
        self.assertGreater(float(mean[0,0]),4.)
        torch.testing.assert_close(peak,local);self.assertEqual(int(d["local_count"]),1)
    def test_geometry_gate_recomputed_for_each_output(self):
        x=torch.tensor([[[.5,.5,1.],[2.,.5,1.]]]);p=torch.tensor([[.6,.4]])
        inp={"query_xyz_m":x,"scene_scale_m":torch.ones(1),"K":torch.eye(3)[None,None],
            "RT":torch.cat([torch.eye(3),torch.zeros(3,1)],1)[None,None],"image_hw":torch.ones(1,1,2)}
        pred={"probabilities":p,"learned_inout_probability":torch.tensor([[.8]])}
        mean=decode_prediction(pred,inp,"global_mean");peak=decode_prediction(pred,inp,"argmax")
        self.assertNotAlmostEqual(float(mean["inout_probability"]),float(peak["inout_probability"]))
        self.assertGreater(float(peak["inout_probability"]),float(mean["inout_probability"]))
    def test_uniform_matches_historical_sampler(self):
        a={"eye_xyz_m":np.zeros(3),"rays_world":np.array([[0,0,1],[1,0,0]]),
            "distance_interval_m":np.array([.1,5.]),"points_per_ray":48}
        for jitter in (False,True):
            np.testing.assert_array_equal(generate_queries(a,"test",3,42,jitter),
                queries(a,"test","uniform",3,42,jitter)[0])
    def test_heatmap_preserves_visible_mass(self):
        x=np.array([[10.,10.,1.],[100.,10.,1.],[10.,10.,-1.]])
        heat,meta=projected_heatmap(x,np.array([.2,.3,.5]),np.eye(3),np.c_[np.eye(3),np.zeros(3)],size=32)
        self.assertAlmostEqual(float(heat.sum()),.2,places=7)
        self.assertAlmostEqual(meta["out_of_frame_mass"],.8,places=7)
    def test_no_visible_heatmap_is_zero(self):
        heat,m=projected_heatmap(np.array([[1.,1.,-1.]]),np.ones(1),np.eye(3),np.c_[np.eye(3),np.zeros(3)],size=32)
        self.assertEqual(float(heat.sum()),0.);self.assertEqual(m["in_frame_mass"],0.)
    def test_legacy_forward_retains_values_and_checkpoint_shape(self):
        model=RayMarchingDecoder(semantic_dim=4,cameras=2,depth_dim=4,hidden=8)
        keys=set(model.state_dict())
        inp={"query_xyz_m":torch.tensor([[[.2,.3,1.],[.4,.3,1.]]]),
            "sampled_semantic":torch.rand(1,2,2,4),"uv":torch.rand(1,2,2,2),
            "delta":torch.zeros(1,2,2),"valid":torch.ones(1,2,2,dtype=torch.bool),
            "K":torch.eye(3)[None,None].repeat(1,2,1,1),
            "RT":torch.cat([torch.eye(3),torch.zeros(3,1)],1)[None,None].repeat(1,2,1,1),
            "image_hw":torch.ones(1,2,2),"scene_scale_m":torch.ones(1)}
        out=model(inp);new=decode_prediction(out,inp,"global_mean")
        torch.testing.assert_close(out["gaze_xyz_m"],new["gaze_xyz_m"])
        torch.testing.assert_close(out["inout_probability"],new["inout_probability"])
        self.assertEqual(keys,set(model.state_dict()))

if __name__=="__main__":unittest.main()
