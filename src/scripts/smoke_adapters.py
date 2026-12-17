#!/usr/bin/env python3
"""Offline foundation-model smoke with a synthetic image, not MVGT evaluation."""
import argparse
import gc
import json
from pathlib import Path
import time
import traceback

from PIL import Image
import torch
from cvgte.adapters import OriginalGazelle, GaTDirection, MultiViewDepth


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', default='/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--models', nargs='+', default=['gazelle', 'gat'], choices=['gazelle', 'gat', 'da3'])
    args = parser.parse_args()
    root = Path(args.project_root); torch.set_num_threads(4)
    report = {}
    for name in args.models:
        try:
            start = time.monotonic()
            if name == 'gazelle':
                model = OriginalGazelle(root, args.device)
                output, features = model.infer([Image.new('RGB', (448, 448), 'grey')], [[.2, .1, .5, .6]])
                result = {'heatmap_shape': list(output['heatmap'][0][0].shape), 'feature_shape': list(features.shape),
                          'finite': bool(torch.isfinite(features).all())}
            elif name == 'gat':
                model = GaTDirection(root, args.device)
                gaze = model.infer([Image.new('RGB', (400, 400), 'grey')], [[100, 100, 250, 250]])
                result = {'shape': list(gaze.shape), 'finite': bool(torch.isfinite(gaze).all())}
            else:
                import numpy as np
                model = MultiViewDepth(root, args.device)
                K = np.array([[[350., 0, 224], [0, 350, 224], [0, 0, 1.]]]).repeat(3, axis=0)
                extrinsics = np.eye(4)[None].repeat(3, axis=0)
                extrinsics[1, 0, 3] = -1.
                extrinsics[2, 1, 3] = -1.
                output = model.infer([Image.new('RGB', (448, 448), 'grey')] * 3, extrinsics, K)
                result = {'shape': list(output.depth.shape), 'finite': bool(np.isfinite(output.depth).all())}
            report[name] = {**result, 'ready': True, 'seconds': time.monotonic() - start, 'synthetic_only': True}
            del model; gc.collect()
        except Exception as exc:
            traceback.print_exc()
            report[name] = {'ready': False, 'error': str(exc), 'synthetic_only': True}
    print(json.dumps(report, indent=2))
    target = root / f'outputs/assets/adapters_{args.device}_smoke.json'
    previous = json.loads(target.read_text()) if target.exists() else {}
    previous.update(report)
    target.write_text(json.dumps(previous, indent=2))
    if not all(row['ready'] for row in report.values()):
        raise SystemExit(2)


if __name__ == '__main__':
    main()
