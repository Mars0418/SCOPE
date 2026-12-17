import unittest
from pathlib import Path
import numpy as np


@unittest.skipUnless(Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project/outputs/direction_swap_v1/Kitchen/manifest.jsonl').exists(), 'server data')
class FourFold(unittest.TestCase):
    def test_seed42_batches_match_direction_swap(self):
        from cvgte import direction_swap_experiment as ds
        from cvgte import direction_swap_4fold as f4
        rows = [r for r in ds.rows_for('Kitchen') if r['split'] == 'train'][:3]
        labels = ds.train_labels()
        for v in ds.VARIANTS:
            a, b = ds.Dataset(rows, v, labels), f4.Dataset(rows, v, labels, 42)
            a.set_epoch(3, True); b.set_epoch(3, True)
            x, _, _ = a.batch(range(3), 'cpu'); y, _, _ = b.batch(range(3), 'cpu')
            for k in x: self.assertTrue(np.array_equal(x[k].numpy(), y[k].numpy()), k)

    def test_seed_changes_jitter_only_when_training(self):
        from cvgte import direction_swap_experiment as ds
        from cvgte import direction_swap_4fold as f4
        rows = [r for r in ds.rows_for('Kitchen') if r['split'] == 'test'][:2]
        a, b = f4.Dataset(rows, 'lookat_psi', None, 42), f4.Dataset(rows, 'lookat_psi', None, 43)
        x, _, _ = a.batch(range(2), 'cpu'); y, _, _ = b.batch(range(2), 'cpu')
        self.assertTrue(np.array_equal(x['query_xyz_m'].numpy(), y['query_xyz_m'].numpy()))
        a.set_epoch(1, True); b.set_epoch(1, True)
        x, _, _ = a.batch(range(2), 'cpu'); y, _, _ = b.batch(range(2), 'cpu')
        self.assertFalse(np.array_equal(x['query_xyz_m'].numpy(), y['query_xyz_m'].numpy()))

    def test_run_dirs(self):
        from cvgte import direction_swap_4fold as f4
        self.assertIn('direction_swap_v1/Kitchen/lookat_psi', str(f4.run_dir('Kitchen', 42, 'lookat_psi')))
        self.assertIn('direction_swap_4fold_v1/Commons/seed42/baseline', str(f4.run_dir('Commons', 42, 'baseline')))
        self.assertIn('direction_swap_4fold_v1/Kitchen/seed43/baseline', str(f4.run_dir('Kitchen', 43, 'baseline')))


if __name__ == '__main__':
    unittest.main()
