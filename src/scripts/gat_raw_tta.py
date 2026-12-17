# 重跑 GaT（与 preprocess_v2 完全相同的去畸变全图 + 去畸变头框 + 官方 transform），保存：
#   raw: 归一化前的 3D 输出（其范数作为"置信度代理"之一）
#   flip: 水平翻转裁剪后的输出（镜像回原坐标系后与原输出的夹角 = TTA 不一致度，另一种置信度代理）
# GaT 本身不输出置信度/不确定度（MLPHead 只有 3 维输出），以上均为代理量。不读任何 GT。
# 用法（Slurm GPU）：python scripts/gat_raw_tta.py <scene>
import json, sys
from pathlib import Path
import cv2
import numpy as np
import torch
from PIL import Image
ROOT = Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project')
sys.path.insert(0, str(ROOT / 'src'))
from cvgte.adapters import GaTDirection
from cvgte.preprocess import undistort_pixel
OUT = ROOT / 'outputs/direction_weight_grid_v1/gat_raw'


def main(scene):
    OUT.mkdir(parents=True, exist_ok=True)
    gat = GaTDirection(ROOT)
    rows = [json.loads(l) for l in open(ROOT / f'outputs/surface_sampling_gt_pi3x/full/shards/{scene}/manifest.jsonl')]
    dest = OUT / f'{scene}.jsonl'; done = set()
    if dest.exists(): done = {json.loads(l)['sample_id'] for l in open(dest)}
    with dest.open('a') as fh:
        for n, r in enumerate(rows):
            if r['sample_id'] in done: continue
            values = []
            for view in r['views']:
                if view['head_bbox_xyxy'] is None: continue
                raw = cv2.cvtColor(cv2.imread(view['image'], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
                Korig = np.asarray(view['K'], np.float64); dist = np.asarray(view['distortion'], np.float64)
                if not dist.size: dist = np.zeros(5)
                x1, y1, x2, y2 = view['head_bbox_xyxy']
                corners = np.array([[x1, y1], [x2, y1], [x1, y2], [x2, y2]])
                c = undistort_pixel(corners, view, Korig); box = np.r_[c.min(0), c.max(0)].tolist()
                full = cv2.undistort(raw, Korig, dist, None, Korig)
                values.append(gat.transform({'images': [np.array(Image.fromarray(full), copy=True)], 'head_bbox': [box]})['images'])
            x = torch.stack(values).to(gat.device)
            with torch.inference_mode():
                g = gat.model(x)['gaze'][:, 0].float().cpu().numpy()
                gf = gat.model(x.flip(-1))['gaze'][:, 0].float().cpu().numpy()
            with np.load(r['feature_cache_path']) as f:
                cached = f['camera_directions_gat']
            unit = g / np.linalg.norm(g, axis=1, keepdims=True)
            fh.write(json.dumps(dict(sample_id=r['sample_id'], raw=g.tolist(), flip=gf.tolist(),
                                     cached_max_abs_diff=float(np.abs(unit - cached).max()))) + '\n'); fh.flush()
            if n % 100 == 0: print(scene, n, r['sample_id'], flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
