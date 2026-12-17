import unittest
import numpy as np
from cvgte.direction_lookat import lookat_rotation, fuse, unit, angle_deg, GAT_BASIS


def view(box, K=((1000., 0, 1000.), (0, 1000., 750.), (0, 0, 1.))):
    return dict(head_bbox_xyxy=box, K=[list(r) for r in K], distortion=[0., 0., 0., 0., 0.])


class DirectionLookat(unittest.TestCase):
    def test_centred_ray_is_identity(self):
        np.testing.assert_allclose(lookat_rotation([0, 0, 1]), np.eye(3), atol=1e-12)

    def test_rotation_orthonormal_and_maps_z(self):
        r = unit([.6, -.2, .7])
        M = lookat_rotation(r)
        np.testing.assert_allclose(M.T @ M, np.eye(3), atol=1e-12)
        np.testing.assert_allclose(M @ [0, 0, 1], r, atol=1e-12)
        self.assertGreater(np.linalg.det(M), 0)

    def test_frontal_face_at_image_edge_points_to_camera(self):
        # A person at the image edge looking at the camera: GaT says 'frontal' ([0,0,-1] after basis).
        K = ((1000., 0, 1000.), (0, 1000., 750.), (0, 0, 1.))
        v = view([1900, 700, 2100, 800], K)  # centre (2000,750) -> 45 deg off-axis
        eye = np.array([1., 0., 1.]) * 300 / np.sqrt(2)
        RT = np.zeros((6, 3, 4)); RT[:, :, :3] = np.eye(3)
        gat = GAT_BASIS @ np.array([0, 0, -1.])  # model output whose basis-mapped value is frontal
        out = fuse([v] + [None] * 5, gat[None], [True, False, False, False, False, False], RT, eye)
        self.assertAlmostEqual(angle_deg(out['lookat_psi'], -eye), 0., places=5)
        self.assertAlmostEqual(angle_deg(out['original'], [0, 0, -1]), 0., places=5)
        self.assertAlmostEqual(out['views'][0]['psi_deg'], 0., places=5)

    def test_back_of_head_view_downweighted(self):
        K = ((1000., 0, 1000.), (0, 1000., 750.), (0, 0, 1.))
        RT = np.zeros((6, 3, 4)); RT[:, :, :3] = np.eye(3)
        # camera 1 rotated 180 deg about y and placed behind the person
        RT[1, :, :3] = np.diag([-1., 1., -1.]); RT[1, :, 3] = [0, 0, 600.]
        eye = np.array([0, 0, 300.])
        v = view([950, 700, 1050, 800], K)
        gat = np.stack([GAT_BASIS @ np.array([0, 0, -1.]), GAT_BASIS @ np.array([0, 0, 1.])])
        out = fuse([v, v, None, None, None, None], gat, [True, True, False, False, False, False], RT, eye)
        w = [d['weight'] for d in out['views']]
        self.assertGreater(w[0], w[1])


if __name__ == '__main__':
    unittest.main()
