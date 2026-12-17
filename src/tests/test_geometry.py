import unittest
import numpy as np
from cvgte.geometry import project, triangulate, cone_rays, ray_frustum_interval, query_points, directions_to_world, depth_alignment


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.K = np.array([[100., 0, 50], [0, 100, 50], [0, 0, 1]])
        self.RT0 = np.c_[np.eye(3), np.zeros(3)]
        self.RT1 = np.c_[np.eye(3), np.array([-1., 0, 0])]

    def test_triangulation_and_transform(self):
        X = np.array([.2, .1, 3.])
        xy = [project(X, self.K, RT)[0] for RT in [self.RT0, self.RT1]]
        pred, errors = triangulate(xy, [self.K] * 2, [self.RT0, self.RT1])
        np.testing.assert_allclose(pred, X, atol=1e-12)
        self.assertLess(errors.max(), 1e-9)
        angle = .7
        R = np.array([[np.cos(angle), 0, np.sin(angle)], [0, 1, 0], [-np.sin(angle), 0, np.cos(angle)]])
        RT = np.c_[R, [10, 20, 30]]
        np.testing.assert_allclose(directions_to_world([R @ [0, 0, 1]], [RT]), [0, 0, 1], atol=1e-12)

    def test_vertical_direction_and_central_ray(self):
        rays = cone_rays([0, 1, 0])
        self.assertEqual(rays.shape, (25, 3))
        np.testing.assert_allclose(np.linalg.norm(rays, axis=1), 1.)
        np.testing.assert_allclose(rays[12], [0, 1, 0])

    def test_frustum_exit_and_unbounded_policy(self):
        eye, direction = np.array([0., 0, 1.]), np.array([1., 0, 0])
        interval = ray_frustum_interval(eye, direction, self.K, self.RT0, 100, 100)
        np.testing.assert_allclose(interval, [0, .5])
        c = {'K': self.K, 'RT': self.RT0, 'width': 100, 'height': 100}
        points, interval = query_points(eye, direction, [c], rng=np.random.default_rng(42))
        self.assertEqual(points.shape, (1200, 3))
        self.assertTrue(np.isfinite(points).all())
        with self.assertRaisesRegex(ValueError, 'Unbounded'):
            query_points(eye, [0, 0, 1], [c])
        with self.assertRaises(ValueError):
            triangulate([[50, 50]], [self.K], [self.RT0])

    def test_camera_length_mismatch_rejected(self):
        with self.assertRaisesRegex(ValueError, 'counts differ'):
            triangulate([[50, 50], [50, 50]], [self.K], [self.RT0, self.RT1])
        with self.assertRaisesRegex(ValueError, 'counts differ'):
            directions_to_world([[0, 0, 1]], [])
        with self.assertRaisesRegex(ValueError, 'counts differ'):
            depth_alignment([0, 0, 1], [{'RT': self.RT0}], [])


if __name__ == '__main__':
    unittest.main()
