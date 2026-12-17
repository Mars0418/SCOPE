import unittest
import numpy as np
from cvgte.preprocess import canonical_camera, undistort_pixel, bounded_queries

class PreprocessTests(unittest.TestCase):
    def test_canonical_pixel_scale(self):
        view = {'width':4000,'height':3000,'K':[[3000,0,2000],[0,3000,1500],[0,0,1]],'distortion':[0,0,0,0,0]}
        K = canonical_camera(view,448)
        point = undistort_pixel([[2000,1500]], view, K)
        np.testing.assert_allclose(point, [[224,224]], atol=1e-5)

    def test_surface_bound_not_gaze_bound(self):
        K=np.array([[100.,0,50],[0,100,50],[0,0,1]])
        camera={'K':K,'RT':np.c_[np.eye(3),np.zeros(3)],'width':100,'height':100}
        config={'head_margin_m':.15,'rays_grid':5,'points_per_ray':48,'spread_degrees':12}
        points, interval=bounded_queries(np.array([0,0,1.]),np.array([0,0,1.]),[camera],[4.],config)
        self.assertEqual(points.shape,(1200,3))
        np.testing.assert_allclose(interval,[.15,3.])
        with self.assertRaisesRegex(ValueError,'central_ray_outside'):
            bounded_queries(np.array([0,0,5.]),np.array([0,0,1.]),[camera],[4.],config)

if __name__=='__main__': unittest.main()
