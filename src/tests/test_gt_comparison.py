"""Evaluation-only pairing and visibility checks; no training code changes."""
import copy
import importlib.util
from pathlib import Path
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/compare_gt_geometry_prior.py'
SPEC = importlib.util.spec_from_file_location('gt_pair_comparison', SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def sample():
    return dict(sample_id='Kitchen/example/0000', target_gt_valid=False, views=[
        dict(camera='Cam1', distance_2d_valid=True, inout_valid=True, inout_gt=1.,
             gt_uv=[.2, .3], predicted_uv=[.3, .3], distance_2d=.1,
             inout_probability=.8, predicted_in_front=True, head_visible=True)])


class PairedComparisonTests(unittest.TestCase):
    def test_equal_protocol_accepted(self):
        rows = [sample()]
        MODULE.validate_pairing({'base': rows, 'same': copy.deepcopy(rows)})

    def test_changed_label_and_mask_rejected(self):
        for field, changed in [('inout_gt', 0.), ('distance_2d_valid', False)]:
            first, second = sample(), sample()
            second['views'][0][field] = changed
            with self.assertRaises(ValueError):
                MODULE.validate_pairing({'base': [first], 'changed': [second]})

    def test_duplicate_or_missing_id_rejected(self):
        with self.assertRaises(ValueError):
            MODULE.validate_pairing({'base': [sample(), sample()]})
        with self.assertRaises(ValueError):
            MODULE.validate_pairing({'base': [sample()], 'missing': []})

    def test_duplicate_camera_rejected(self):
        row = sample()
        row['views'].append(copy.deepcopy(row['views'][0]))
        with self.assertRaises(ValueError):
            MODULE.validate_pairing({'base': [row]})

    def test_head_box_availability_groups(self):
        available, missing = sample(), sample()
        missing['sample_id'] = 'Kitchen/example/0001'
        missing['views'][0]['head_visible'] = False
        grouped = MODULE.head_box_summary([available, missing])
        self.assertEqual(grouped['view_localization']['available']['n'], 1)
        self.assertEqual(grouped['view_localization']['missing']['mean'], .1)
        self.assertEqual(grouped['sample_groups']['zero']['predicted_samples'], 1)
        self.assertEqual(grouped['sample_groups']['one']['predicted_samples'], 1)

    def test_occluded_inside_not_out(self):
        row = sample()
        value = MODULE.visibility_summary([row], {(row['sample_id'], 'Cam1'): 'occlusion'})['occlusion']
        self.assertEqual(value['positive_labels'], 1)
        self.assertEqual(value['inside_recall_at_0_5'], 1.)
        self.assertEqual(value['localization']['n'], 1)

    def test_statistics_empty_and_nonfinite(self):
        self.assertEqual(MODULE.stats([])['n'], 0)
        self.assertEqual(MODULE.stats([1., 2.])['mean'], 1.5)
        with self.assertRaises(ValueError):
            MODULE.stats([float('nan')])


if __name__ == '__main__':
    unittest.main()
