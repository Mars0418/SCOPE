import unittest
from pathlib import Path
import numpy as np
import torch


@unittest.skipUnless(Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project/outputs/a3_surface_4fold_v1/surface_proposals_a1.npz').exists(), 'server')
class Semantic(unittest.TestCase):
    def rows(self):
        from cvgte import direction_swap_experiment as ds
        return [r for r in ds.rows_for('Kitchen') if r['split'] == 'test'][:2]

    def test_heat_runner_zero_init_equals_base(self):
        from cvgte import semantic_study as ss, direction_swap_4fold as f4
        from cvgte.model import RayMarchingDecoder
        rows = self.rows()
        x, _, _ = ss.Dataset(rows, None, 42, dict(sem='v2')).batch(range(2), 'cpu')
        x['heatmap'] = torch.rand(2, 6, 64, 64); x['head'] = torch.ones(2, 6, dtype=torch.bool)
        init = torch.load(f4.init_path(42), map_location='cpu', weights_only=True)
        base = RayMarchingDecoder(**init['model_arguments']); base.load_state_dict(init['state_dict'])
        heat, _, _ = ss.build_model(ss.VARIANTS['A3_heat'], 42)
        with torch.no_grad():
            a, b = base(x), ss.HeatRunner(heat)(x)
        self.assertTrue(torch.allclose(a['gaze_xyz_m'], b['gaze_xyz_m'], atol=1e-4))

    def test_nosem_is_zero_and_a3_inputs_otherwise_identical(self):
        from cvgte import semantic_study as ss, a3_surface_experiment as a3
        rows = self.rows()
        x, _, _ = ss.Dataset(rows, None, 42, ss.VARIANTS['A3_noSem']).batch(range(2), 'cpu')
        y, _, _ = a3.Dataset(rows, 'lookat_psi', None, 42).batch(range(2), 'cpu')
        self.assertEqual(float(x['semantic'].abs().sum()), 0.)
        self.assertTrue(torch.equal(x['query_xyz_m'], y['query_xyz_m']))


if __name__ == '__main__':
    unittest.main()
