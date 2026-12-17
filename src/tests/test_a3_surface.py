import unittest
from pathlib import Path
import numpy as np


@unittest.skipUnless(Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project/outputs/a3_surface_4fold_v1/surface_proposals_a1.npz').exists(), 'table')
class A3(unittest.TestCase):
    def test_queries_budget_and_range(self):
        from cvgte import direction_swap_experiment as ds, a3_surface_experiment as a3
        rows = [r for r in ds.rows_for('Kitchen') if r['split'] == 'test'][:3]
        x, _, _ = a3.Dataset(rows, 'lookat_psi', None, 42).batch(range(3), 'cpu')
        self.assertEqual(tuple(x['query_xyz_m'].shape[1:]), (1200, 3))
        for i, r in enumerate(rows):
            a = ds.scene_input(r, 'lookat_psi'); lo, hi = a['distance_interval_m']
            d = np.linalg.norm(x['query_xyz_m'][i].numpy() - a['eye_xyz_m'], axis=-1)
            self.assertTrue((d >= lo - 1e-3).all() and (d <= hi + 1e-3).all())

    def test_differs_from_uniform_when_surfaces_exist(self):
        from cvgte import direction_swap_experiment as ds, direction_swap_4fold as f4, a3_surface_experiment as a3
        rows = [r for r in ds.rows_for('Kitchen') if r['split'] == 'test'][:3]
        x, _, _ = a3.Dataset(rows, 'lookat_psi', None, 42).batch(range(3), 'cpu')
        y, _, _ = f4.Dataset(rows, 'lookat_psi', None, 42).batch(range(3), 'cpu')
        self.assertFalse(np.array_equal(x['query_xyz_m'].numpy(), y['query_xyz_m'].numpy()))


if __name__ == '__main__':
    unittest.main()
