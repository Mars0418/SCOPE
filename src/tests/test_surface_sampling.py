
import unittest
import numpy as np
from cvgte.surface_sampling import surface_proposals,queries,rasterize_depth
class SurfaceTests(unittest.TestCase):
    def fixture(self):
        return dict(eye_xyz_m=np.zeros(3),rays_world=np.array([[0,0,1.],[1,0,0]]),
            distance_interval_m=np.array([1.,10.]),points_per_ray=np.int32(48),
            surface_counts=np.array([2,0]),surface_centers=np.array([[3.,7.,0,0,0,0,0,0],[0.]*8]),
            surface_widths=np.full((2,8),.1))
    def test_exact_budget_and_fallback(self):
        a=self.fixture();u,_=queries(a,'a','uniform');m,fall=queries(a,'a','surface_mixed')
        self.assertEqual(u.shape,(96,3));self.assertEqual(fall,1);np.testing.assert_array_equal(u[48:],m[48:])
        self.assertTrue(np.all(np.linalg.norm(m,axis=1)>=1));self.assertTrue(np.all(np.linalg.norm(m,axis=1)<=10))
    def test_deterministic_jitter(self):
        a=self.fixture()
        np.testing.assert_array_equal(queries(a,'a','surface_mixed',2,jitter=True)[0],queries(a,'a','surface_mixed',2,jitter=True)[0])
        self.assertFalse(np.array_equal(queries(a,'a','surface_mixed',2,jitter=True)[0],queries(a,'a','surface_mixed',3,jitter=True)[0]))
    def test_multilayer_and_offray(self):
        rng=np.random.default_rng(42);near=np.c_[rng.normal(0,.001,(30,2)),np.full(30,3)]
        far=np.c_[rng.normal(0,.001,(30,2)),np.full(30,7)]
        centers,widths,counts=surface_proposals(np.zeros(3),np.array([[0,0,1.]]),np.r_[near,far,[[100,0,4]]],1,[1,10])
        self.assertEqual(counts[0],2);np.testing.assert_allclose(centers[0,:2],[3,7])
    def test_no_gt_dependency(self):
        a=self.fixture();q,_=queries(a,'a','surface_mixed')
        a.update(target_3d=[100,200,300],pseudo_uv=np.full((6,2),np.nan),GT=[0,0,0])
        np.testing.assert_array_equal(q,queries(a,'a','surface_mixed')[0])
    def test_empty_surface_fallback(self):
        a=self.fixture();a['surface_counts'][:]=0
        np.testing.assert_array_equal(queries(a,'a','uniform',3,jitter=True)[0],queries(a,'a','surface_mixed',3,jitter=True)[0])
    def test_zbuffer_nearer_point(self):
        points=np.array([[[[0,0,2],[0,0,4]]]],float);valid=np.ones((1,1,2),bool)
        d,m=rasterize_depth(points,valid,np.eye(3)[None],np.eye(4)[None],2,2)
        self.assertEqual(d[0,0,0],2);self.assertEqual(int(m.sum()),1)
if __name__=='__main__':unittest.main()
