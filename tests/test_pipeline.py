import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from scope.demo import synthetic
from scope.runner import epoch, files
from scope.model import SCOPE
from scope.weights import verify, load_model


class PipelineTest(unittest.TestCase):
    def test_masked_candidates_and_checkpoint_roundtrip(self):
        torch.manual_seed(42)
        x = {k: v[None] for k, v in synthetic(2).items()}
        x["query_mask"][0, -5:] = False
        model = SCOPE().eval()
        with torch.no_grad(), tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "model.pt"
            torch.save(model.state_dict(), p)
            y = load_model(p)(x)
            self.assertEqual(y["probabilities"][0, -5:].sum().item(), 0.0)
            x["query_xyz_m"][0, -5:] = 100
            torch.testing.assert_close(model(x)["gaze_xyz_m"], y["gaze_xyz_m"])
            with self.assertRaises(ValueError):
                verify(p, {"sha256": "0" * 64})

    def test_ragged_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i in range(2):
                x = synthetic(1, i)
                for k in ("query_xyz_m", "query_mask"):
                    x[k] = x[k][: 20 + i]
                np.savez(root / f"{i}.npz", **x)
                (root / f"{i}.json").write_text(json.dumps({"target_xyz": [0.1, 0.1, 1.0]}))
            model = SCOPE()
            opt = torch.optim.Adam(model.parameters(), lr=0.0001)
            before = model.direction_head.weight.detach().clone()
            result = epoch(
                model, files(root), SimpleNamespace(dataset="gfie", device="cpu", batch_size=2), opt
            )
            self.assertEqual(result["valid_3d"], 2)
            self.assertFalse(torch.equal(before, model.direction_head.weight))
