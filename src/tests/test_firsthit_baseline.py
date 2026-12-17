import unittest
import numpy as np
from cvgte.firsthit_baseline import march, head_diameter


class FirstHit(unittest.TestCase):
    def setUp(self):
        self.K = np.array([[[100., 0, 50], [0, 100., 50], [0, 0, 1]]])
        self.RT = np.zeros((1, 3, 4)); self.RT[0, :, :3] = np.eye(3)

    def test_plane_hit(self):
        depth = np.full((1, 100, 100), 200.); valid = np.ones_like(depth, bool)
        xyz, info = march(np.array([0, 0, 20.]), np.array([0, 0, 1.]), 5, 400, depth, valid, self.K, self.RT, (100, 100), 'carving')
        self.assertTrue(info['hit']); self.assertAlmostEqual(xyz[2], 200., delta=2.)

    def test_occluder_in_other_camera_does_not_stop_carving(self):
        # camera 0 sees the plane at 200; camera 1 (same pose) has a near occluder at 50 everywhere.
        K = np.repeat(self.K, 2, 0); RT = np.repeat(self.RT, 2, 0)
        depth = np.stack([np.full((100, 100), 200.), np.full((100, 100), 50.)]); valid = np.ones_like(depth, bool)
        xyz, info = march(np.array([0, 0, 20.]), np.array([0, 0, 1.]), 5, 400, depth, valid, K, RT, (100, 100), 'carving')
        self.assertAlmostEqual(xyz[2], 200., delta=2.)

    def test_no_observation_returns_end(self):
        depth = np.zeros((1, 100, 100)); valid = np.zeros_like(depth, bool)
        xyz, info = march(np.array([0, 0, 20.]), np.array([0, 0, 1.]), 5, 300, depth, valid, self.K, self.RT, (100, 100), 'majority')
        self.assertFalse(info['hit']); self.assertAlmostEqual(xyz[2], 320.)

    def test_surface_rule_ignores_pure_occlusion(self):
        # one camera, occluder at 100 seen only by that camera; the point behind it is not 'on a surface'
        depth = np.full((1, 100, 100), 100.); valid = np.ones_like(depth, bool)
        xyz, info = march(np.array([0, 0, 20.]), np.array([0, 0, 1.]), 5, 400, depth, valid, self.K, self.RT, (100, 100), 'carving_surface')
        self.assertAlmostEqual(xyz[2], 100., delta=2.)  # still hits the surface itself
        K = np.repeat(self.K, 2, 0); RT = np.repeat(self.RT, 2, 0)
        RT[1, :, 3] = [0, 0, -1000.]  # camera 1 far behind, sees nothing valid
        d2 = np.stack([np.full((100, 100), 100.), np.zeros((100, 100))]); v2 = d2 > 0
        xyz2, _ = march(np.array([0, 0, 20.]), np.array([0, 0, 1.]), 5, 400, d2, v2, K, RT, (100, 100), 'carving_surface')
        self.assertAlmostEqual(xyz2[2], 100., delta=2.)

    def test_head_diameter(self):
        views = [dict(head_bbox_xyxy=[40, 40, 60, 60], K=[[100., 0, 50], [0, 100., 50], [0, 0, 1]])]
        self.assertAlmostEqual(head_diameter(views, self.RT, np.array([0, 0, 100.])), 20.)


if __name__ == '__main__':
    unittest.main()
