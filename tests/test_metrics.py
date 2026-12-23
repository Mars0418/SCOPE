import unittest
import numpy as np
from scope.utils.metrics import backproject, heatmap_scores, pair_metrics
from scripts.aggregate import aggregate


class MetricsTest(unittest.TestCase):
    def test_visibility_and_hierarchy(self):
        # One main camera has two valid estimates, another only one.
        rows = [
            dict(sample_id=i, primary=j, secondary=k, label=y, score=p, distance_m=d)
            for i, j, k, y, p, d in [
                (0, 1, 2, 1, 0.9, 0),
                (0, 1, 3, 1, 0.9, 2),
                (0, 2, 1, 1, 0.8, 5),
                (0, 2, 3, 1, 0.3, 99),
                (1, 1, 2, 0, 0.5, 7),
            ]
        ]
        out = pair_metrics(rows)
        self.assertEqual(out["distance_m"], 5.0)
        self.assertEqual(out["ap"], 1.0)
        with self.assertRaises(ValueError):
            aggregate([dict(seed=42, fold="Lab", ap=1)], ["Lab", "Shop"], [42])

    def test_invalid_and_out(self):
        d = np.array([[0.0, 1.0], [3.0, np.nan]])
        point, reason = backproject([0, 0], d, np.eye(3), 0.5)
        self.assertEqual(reason, "mean_depth")
        np.testing.assert_equal(point, [0, 0, 2])
        self.assertEqual(backproject([0, 0], None, None, 0.49)[1], "predicted_out")

    def test_tied_scores_and_border(self):
        auc, l2 = heatmap_scores(np.zeros((64, 64)), [1.0, 0.0], [640, 480])
        self.assertEqual((auc, l2), (0.5, 1.0))
