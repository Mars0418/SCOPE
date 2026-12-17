
import unittest
import numpy as np
import torch
from cvgte.model import RayMarchingDecoder,self_supervised_loss
from cvgte.surface_sampling import queries
class GTModelTests(unittest.TestCase):
    def test_GT_loss_updates_all_prediction_heads(self):
        torch.manual_seed(42);torch.set_num_threads(2)
        a=dict(eye_xyz_m=np.zeros(3),rays_world=np.array([[0,0,1.]]),distance_interval_m=[1,3],points_per_ray=48,
            surface_counts=np.array([1]),surface_centers=np.array([[2.,0,0,0,0,0,0,0]]),surface_widths=np.full((1,8),.1))
        for strategy in ['uniform','surface_mixed']:
            q=queries(a,'synthetic',strategy)[0]
            K=torch.tensor([[10.,0,8],[0,10,8],[0,0,1.]])[None,None].repeat(1,6,1,1)
            RT=torch.cat([torch.eye(3),torch.zeros(3,1)],1)[None,None].repeat(1,6,1,1)
            inp=dict(query_xyz_m=torch.from_numpy(q)[None],K=K,RT=RT,image_hw=torch.full((1,6,2),16.),
                semantic=torch.rand(1,6,8,4,4),depth_m=torch.full((1,6,16,16),2.),
                depth_valid=torch.ones((1,6,16,16),dtype=torch.bool),scene_scale_m=torch.ones(1))
            gt=dict(uv=torch.full((1,6,2),.5),location_valid=torch.ones((1,6),dtype=torch.bool),
                inout=torch.ones((1,6)),inout_valid=torch.ones((1,6),dtype=torch.bool))
            model=RayMarchingDecoder(semantic_dim=8,depth_dim=4,hidden=8)
            pred=model(inp);loss,details=self_supervised_loss(pred,gt);loss.backward()
            self.assertTrue(torch.isfinite(loss));self.assertEqual(int(details['supervised_samples']),1)
            for prefix in ['depth_encoder','point_head','inout_head']:
                gradients=[p.grad for n,p in model.named_parameters() if n.startswith(prefix)]
                self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in gradients))
            self.assertAlmostEqual(float(pred['probabilities'].detach().sum()),1.,places=5)
if __name__=='__main__':unittest.main()
