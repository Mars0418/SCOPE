import unittest
from pathlib import Path
import numpy as np
import torch


@unittest.skipUnless(Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project/outputs/direction_weight_grid_v1/grid.json').exists(), 'grid')
class A4(unittest.TestCase):
    def test_all_rows_have_valid_candidates(self):
        """Label-free input eligibility for the A4 directions (same rule as setup) on every fold's rows."""
        from cvgte import direction_swap_experiment as ds, a4_direction_experiment as a4
        from cvgte.model import camera_project, sample_maps
        from cvgte.surface_sampling import queries
        from cvgte.geometry import cone_rays
        bad = []
        for fold in a4.FOLDS:
            cfg = a4.fold_config(fold)
            for r in ds.rows_for(fold):
                a = ds.scene_input(r, 'baseline'); d = a4.table(cfg)[r['sample_id']]
                a['rays_world'] = cone_rays(d, 5, 12).astype(np.float32)
                q = queries(a, r['sample_id'], 'uniform')[0]
                uv, z, valid = camera_project(torch.from_numpy(q)[None], torch.from_numpy(a['K'])[None], torch.from_numpy(a['RT'])[None], torch.from_numpy(a['image_hw'])[None])
                depth = sample_maps(torch.from_numpy(a['depth_m'])[None, :, None], uv).squeeze(-1)
                if not bool((valid & (depth > 0)).any()): bad.append((fold, r['sample_id']))
        self.assertEqual(bad, [])

    def test_fold_configs(self):
        from cvgte import a4_direction_experiment as a4
        self.assertEqual({f: a4.fold_config(f) for f in a4.FOLDS},
                         {'Commons': 'psi_norm_8_0.15_2', 'Kitchen': 'psi_norm_4_0.3_2', 'Lab': 'psi_norm_4_0.3_2', 'Shop': 'psi_norm_4_0.3_2'})


if __name__ == '__main__':
    unittest.main()
