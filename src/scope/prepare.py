"""Build SCOPE inputs from calibrated RGB or RGB-D observations in centimeters."""
import argparse
import csv
from functools import partial
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from .conditioning import fuse_views, head_condition, local_frame
from .geometry.candidates import ray_select
from .geometry.projection import camera_project, sample_maps
from .geometry.multiview import supported, voxel_points, rasterize_depth


class Encoders:
    def __init__(self, args):
        from transformers import AutoModel
        from torchvision.transforms import Compose
        sys.path.insert(0, str(args.gat_source.resolve()))
        from src.models.gat_model import GaT, Swin3D, HeadDict, MLPHead
        from src.data.components.transforms import BboxReshape, ToImage, Crop, Concatenate, ToTensor, Normalize
        self.device = args.device
        head = partial(MLPHead, hidden_dim=256, num_layers=1, out_features=3)
        if args.omnivore:
            encoder = Swin3D.__new__(Swin3D)
            torch.nn.Module.__init__(encoder)
            encoder.encoder = torch.hub.load(str(args.omnivore), 'omnivore_swinT',
                                             source='local', pretrained=False).trunk
            encoder.output_features = encoder.encoder.num_features
        else:
            encoder = Swin3D(pretrained=False)
        self.gat = GaT(encoder, HeadDict(['gaze'], [head]))
        self.gat.load_state_dict(torch.load(args.gat, map_location='cpu', weights_only=True)['state_dict'])
        self.gat.eval().to(self.device)
        self.crop = Compose([BboxReshape(square=True, ratio=-.1), ToImage(), Crop(224),
                             Concatenate(), ToTensor(), Normalize([.485, .456, .406], [.229, .224, .225])])
        self.sig = AutoModel.from_pretrained(args.siglip, torch_dtype=torch.float32).vision_model.eval().to(self.device)
        self.pi = None
        if args.pi3x:
            from pi3.models.pi3x import Pi3X
            from safetensors.torch import load_file
            self.pi = Pi3X(use_multimodal=True)
            self.pi.load_state_dict(load_file(str(args.pi3x)))
            self.pi.eval().cuda()

    @torch.inference_mode()
    def __call__(self, images, views, height):
        crops = [self.crop({'images': [im.copy()], 'head_bbox': [v['head_bbox_xyxy']]})['images']
                 for im, v in zip(images, views) if v.get('head_bbox_xyxy') is not None]
        if not crops:
            raise ValueError('At least one head box is required')
        raw = self.gat(torch.stack(crops).to(self.device))['gaze'][:, 0].float().cpu().numpy()
        semantic = []
        for image in images:
            rgb = cv2.resize(image, (512, height), interpolation=cv2.INTER_AREA)
            x = torch.from_numpy(rgb).float().permute(2, 0, 1)[None].to(self.device) / 255
            tokens = self.sig(pixel_values=(x - .5) / .5, interpolate_pos_encoding=True).last_hidden_state
            semantic.append(tokens.reshape(height // 16, 32, 1152).permute(2, 0, 1).half().cpu().numpy())
        return raw, np.stack(semantic)


def gfie_rows(root, split):
    fx, fy, cx, cy = map(float, np.load(root / 'CameraKinect.npy'))
    with (root / f'{split}_annotation.txt').open() as stream:
        for r in csv.DictReader(stream):
            sid = f"{split}/scene{int(r['scene_id'])}/{int(r['frame_id']):04d}"
            view = dict(rgb=f'rgb/{sid}.jpg', depth=f'depth/{sid}.npy',
                        K=[[fx, 0, cx], [0, fy, cy], [0, 0, 1]], RT=np.eye(4)[:3].tolist(),
                        head_bbox_xyxy=[int(r[k]) for k in ('h_x_min','h_y_min','h_x_max','h_y_max')])
            yield dict(sample_id=sid, eye_cm=[100*float(r['eye_'+k]) for k in 'XYZ'],
                       views=[view], r0=3.255826234817505, sigma_deg=28.78855633683283,
                       labels=dict(target_xyz=[100*float(r['gaze_'+k]) for k in 'XYZ'],
                                   common_localization=0 <= float(r['gaze_u']) <= 1920 and 0 <= float(r['gaze_v']) <= 1080))


def geometry(views, images, K, poses, root, scale, pi):
    if all('depth' in v for v in views):
        depths, clouds = [], []
        for v, im, k, pose in zip(views, images, K, poses):
            d = np.load(root / v['depth'], allow_pickle=False).astype('f') * 100
            if d.shape != im.shape[:2]:
                raise ValueError('Use camera-Z in meters aligned to the undistorted RGB image')
            d[~np.isfinite(d) | (d <= 0)] = 0
            depths.append(d)
            stride = 6 if len(views) == 1 else 4
            y, x = np.mgrid[stride//2:d.shape[0]:stride, stride//2:d.shape[1]:stride]
            good = d[y, x] > 0
            z = d[y[good], x[good]]
            xyz = np.stack([(x[good]+.5-k[0,2])/k[0,0]*z, (y[good]+.5-k[1,2])/k[1,1]*z, z], -1)
            clouds.append(xyz @ pose[:3,:3].T + pose[:3,3])
        return np.concatenate(clouds).astype('f'), depths
    if pi is None or len(views) < 3 or any('depth' in v for v in views):
        raise ValueError('Supply aligned depths for all views or Pi3X for >= 3 calibrated RGB views')
    from .geometry.reconstruction import reconstruct
    hw = np.array(images[0].shape[:2])
    native = np.stack([cv2.resize(im, (448, 336), interpolation=cv2.INTER_AREA) for im in images])
    kn = np.diag([448/hw[1], 336/hw[0], 1]) @ K
    g = reconstruct(pi, native, kn, poses)
    valid = g['valid'] & np.isfinite(g['points']).all(-1)
    keep = supported(g['points'], valid, kn, poses)
    cloud = voxel_points(g['points'][keep], scale * .002)
    if len(cloud) > 50000:
        cloud = cloud[np.linspace(0, len(cloud)-1, 50000, dtype=int)]
    raster_k = np.diag([448/hw[1], 448/hw[0], 1]) @ K
    depths, _ = rasterize_depth(g['points'], valid, raster_k, poses, 448, 448)
    return cloud, depths


def prepare(row, root, encoders):
    views = row['views']
    n = len(views)
    if not 1 <= n <= 6:
        raise ValueError('Expected 1–6 calibrated views')
    images = []
    for v in views:
        im = cv2.imread(str(root / v['rgb']))
        if im is None:
            raise FileNotFoundError(v['rgb'])
        images.append(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        v.update(height=im.shape[0], width=im.shape[1], distortion=[])
    if len({im.shape for im in images}) != 1:
        raise ValueError('Use the same RGB dimensions for synchronized cameras')
    eye = np.asarray(row['eye_cm'], float)
    K = np.array([v['K'] for v in views], float)
    rt = np.array([v['RT'] for v in views], float)
    poses = np.linalg.inv(np.concatenate([rt, np.tile([0, 0, 0, 1], (n, 1, 1))], 1))
    scale = float(np.linalg.norm(poses[:, :3, 3] - eye, axis=1).mean())
    raw, sem = encoders(images, views, 288 if n == 1 else 384)
    head = np.array([v.get('head_bbox_xyxy') is not None for v in views])
    direction, detail, _ = fuse_views(views, raw, head, rt, eye, np.linalg.norm(raw, axis=1), row['r0'])
    cloud, depths = geometry(views, images, K, poses, root, scale, encoders.pi)
    if not len(cloud):
        raise ValueError('Empty observed surface')
    interval = np.array([.03*scale, np.percentile(np.linalg.norm(cloud-eye, axis=1), 95)], 'f')
    pts, _, _ = ray_select(cloud, eye, direction, interval, scale, row['sample_id'], row['sigma_deg'])
    if not len(pts):
        raise ValueError('No surface candidates')
    h, w = (252, 448) if n == 1 else ((192, 256) if 'depth' in views[0] else (448, 448))
    ih, iw = images[0].shape[:2]
    k = np.tile(np.eye(3, dtype='f'), (6, 1, 1))
    k[:n] = np.diag([w/iw, h/ih, 1]) @ K
    if n == 1:
        k[:] = k[0]
    RT = np.tile(np.eye(4, dtype='f')[:3], (6, 1, 1))
    RT[:n] = rt
    RT[n:, 2, 3] = -1e7
    d = np.zeros((6, h, w), 'f')
    for j, depth in enumerate(depths):
        d[j] = cv2.resize(depth, (w, h), interpolation=cv2.INTER_NEAREST)
    hw = np.tile(np.array([h, w], 'f'), (6, 1))
    uv, _, valid = camera_project(*[torch.from_numpy(a)[None] for a in (pts, k, RT, hw)])
    z = torch.from_numpy(d)
    depth = sample_maps(z[None, :, None], uv).squeeze(-1)
    mask = F.grid_sample((z > 0).float()[:, None], (2*uv-1).reshape(6, 1, -1, 2),
                         mode='nearest', align_corners=False).reshape_as(valid)
    support = (valid & (depth > 0) & (mask > .5)).any(1)[0].numpy()
    if not support.any():
        raise ValueError('No valid candidate projections')
    cond = head_condition(row, eye.astype('f'), direction, RT, detail)
    if 1 < n < 6:
        cond['local_frame'] = local_frame(direction, rt)
    return dict(cond, K=k, RT=RT, image_hw=hw, depth_m=d, depth_valid=d>0,
                direction_world=direction.astype('f'), scene_scale_m=np.float32(scale),
                semantic=np.pad(sem, ((0,6-n),(0,0),(0,0),(0,0))), query_xyz_m=pts, query_mask=support)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--gfie', choices=['train', 'valid', 'test'])
    mode.add_argument('--manifest', type=Path)
    p.add_argument('--gat-source', type=Path, required=True)
    p.add_argument('--gat', type=Path, required=True)
    p.add_argument('--omnivore', type=Path)
    p.add_argument('--siglip', default='google/siglip2-so400m-patch16-512')
    p.add_argument('--pi3x', type=Path)
    p.add_argument('--device', default='cpu')
    p.add_argument('--limit', type=int)
    a = p.parse_args()
    rows = gfie_rows(a.root, a.gfie) if a.gfie else map(json.loads, a.manifest.open())
    encoders = Encoders(a)
    a.output.mkdir(parents=True, exist_ok=False)
    for i, row in enumerate(rows):
        if a.limit is not None and i >= a.limit:
            break
        x = prepare(row, a.root, encoders)
        np.savez_compressed(a.output / f'{i:07}.npz', **x)
        meta = dict(row.get('labels', {}), sample_id=row['sample_id'])
        (a.output / f'{i:07}.json').write_text(json.dumps(meta, allow_nan=False))
