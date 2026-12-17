import unittest
from pathlib import Path
import numpy as np
import torch
from cvgte.model_los import los_features, LOSRayMarchingDecoder
from cvgte.model import RayMarchingDecoder


class LOS(unittest.TestCase):
    def test_transmittance_first_hit(self):
        # one camera, one ray of 6 points: free, free, behind-surface (occupied), occupied, ...
        delta = torch.tensor([[[.5, .4, -.02, -.1, -.2, -.3]]])
        valid = torch.ones_like(delta, dtype=torch.bool)
        f, d = los_features(delta, valid, 6)
        hit = d['hit'][0, 0]
        self.assertEqual(int(hit.argmax()), 2)
        self.assertGreater(float(d['log_t'][0, 0, 1]), -1e-3)
        self.assertLess(float(d['log_t'][0, 0, 4]), -5)

    def test_any_free_camera_carves(self):
        # camera 0 is occluded (negative delta), camera 1 sees the point as free -> not occupied
        delta = torch.tensor([[[-.2, -.2], [.3, -.2]]])
        valid = torch.ones_like(delta, dtype=torch.bool)
        _, d = los_features(delta, valid, 2)
        self.assertLess(float(d['alpha'][0, 0, 0]), .01)
        self.assertGreater(float(d['alpha'][0, 0, 1]), .99)

    def test_unobserved_is_free(self):
        delta = torch.zeros(1, 2, 4); valid = torch.zeros_like(delta, dtype=torch.bool)
        _, d = los_features(delta, valid, 4)
        self.assertTrue(torch.all(d['alpha'] == 0))

    def test_zero_init_equals_base_on_random_input(self):
        torch.manual_seed(0)
        args = dict(semantic_dim=8, depth_dim=4, hidden=16, cameras=2)
        base = RayMarchingDecoder(**args)
        los = LOSRayMarchingDecoder.from_base_state(base.state_dict(), args, points_per_ray=4)
        K = torch.tensor([[[50., 0, 32], [0, 50., 32], [0, 0, 1]]]).repeat(1, 2, 1, 1)
        RT = torch.zeros(1, 2, 3, 4); RT[..., :3] = torch.eye(3)
        cache = dict(query_xyz_m=torch.tensor([[[0., 0, z] for z in (1, 2, 3, 4)] * 2]).float() + torch.tensor([0., 0, 0]),
                     semantic=torch.randn(1, 2, 8, 8, 8), depth_m=torch.full((1, 2, 64, 64), 2.5), depth_valid=torch.ones(1, 2, 64, 64, dtype=torch.bool),
                     K=K, RT=RT, image_hw=torch.full((1, 2, 2), 64.), scene_scale_m=torch.tensor([3.]))
        a, b = base(cache), los(cache)
        self.assertTrue(torch.allclose(a['log_probabilities'], b['log_probabilities'], atol=1e-6))
        self.assertTrue(torch.allclose(a['gaze_xyz_m'], b['gaze_xyz_m'], atol=1e-6))


@unittest.skipUnless(Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project/outputs/los_4fold_v1/initial_state_los_seed42.pt').exists(), 'server init')
class LOSReal(unittest.TestCase):
    def test_init_equals_lookat_psi_on_real_batch(self):
        from cvgte import direction_swap_experiment as ds, direction_swap_4fold as f4, los_experiment as le
        rows = [r for r in ds.rows_for('Kitchen') if r['split'] == 'test'][:2]
        x, _, _ = f4.Dataset(rows, 'lookat_psi', None, 42).batch(range(2), 'cpu')
        c = torch.load(f4.init_path(42), map_location='cpu', weights_only=True)
        base = RayMarchingDecoder(**c['model_arguments']); base.load_state_dict(c['state_dict'])
        los, _ = le.load_model(le.INIT)
        with torch.no_grad():
            a, b = base(x), los(x)
        self.assertTrue(torch.allclose(a['gaze_xyz_m'], b['gaze_xyz_m'], atol=1e-4))
        self.assertGreater(float(b['los_hit'].sum(-1).mean()), 0)


if __name__ == '__main__':
    unittest.main()
