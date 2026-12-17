# 为 S 系列提取替代语义特征 + Gaze-LLE 热图（env: envs/encoders）。不读任何 GT。
# 几何约定与原管线一致：原图缩放到 W×H，内参按 W/width、H/height 缩放后去畸变；归一化 uv∈[0,1] 含义不变。
#   dino448ar : DINOv2 ViT-L/14（同一权重），448×336，32×24 token，1024 维（保宽高比；编码器对照基线）
#   dino896   : 同上，896×672，64×48 token
#   siglip2   : SigLIP2-so400m/16 视觉塔，512×384，32×24 token，1152 维（插值位置编码）
#   clip      : CLIP ViT-L/14-336 视觉塔，448×336，32×24 token，1024 维（插值位置编码）
#   heat      : 原版 Gaze-LLE 热图（448×448 压缩输入，与原管线完全相同；以该视角头框为条件），64×64；无头框视角 mask=0
# 用法（GPU）：python scripts/extract_encoder_features.py <scene>
import json, os, sys, time
from pathlib import Path
import cv2
import numpy as np
import torch
from PIL import Image
ROOT = Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project')
sys.path.insert(0, str(ROOT / 'src'))
os.environ['XFORMERS_DISABLED'] = '1'
from cvgte.adapters import OriginalGazelle, asset_paths, local_hub_only
from cvgte.preprocess import canonical_camera, undistort_pixel
OUT = ROOT / 'outputs/encoder_features_v1'
SIZES = {'dino448ar': (448, 336), 'dino896': (896, 672), 'siglip2': (512, 384), 'clip': (448, 336)}
dev = 'cuda'


def scaled_undistort(raw, view, W, H):
    K = np.asarray(view['K'], np.float64).copy(); K[0] *= W / view['width']; K[1] *= H / view['height']
    dist = np.asarray(view['distortion'], np.float64)
    small = cv2.resize(raw, (W, H), interpolation=cv2.INTER_AREA)
    return cv2.undistort(small, K, dist if dist.size else np.zeros(5), None, K)


def build():
    vendor = ROOT / 'src/vendor'
    with local_hub_only(vendor) as load:
        dino = load(str(vendor / 'dinov2'), 'dinov2_vitl14', source='local', pretrained=False)
    dino.load_state_dict(torch.load(asset_paths(ROOT, ['dino'])['dino'], map_location='cpu', weights_only=True), strict=True)
    dino = dino.eval().to(dev)
    from transformers import AutoModel
    sig = AutoModel.from_pretrained(ROOT / 'models/siglip2-so400m-patch16-512', torch_dtype=torch.float32).vision_model.eval().to(dev)
    from transformers import CLIPVisionModel
    clip = CLIPVisionModel.from_pretrained(ROOT / 'models/clip-vit-large-patch14-336', torch_dtype=torch.float32).eval().to(dev)
    gazelle = OriginalGazelle(ROOT, dev)
    return dino, sig, clip, gazelle


def norm(img, mean, std):
    t = torch.from_numpy(img).float().div(255).permute(2, 0, 1)
    return ((t - torch.tensor(mean)[:, None, None]) / torch.tensor(std)[:, None, None])[None].to(dev)


@torch.inference_mode()
def encode(models, imgs):
    dino, sig, clip, _ = models; out = {}
    for name in ['dino448ar', 'dino896']:
        x = torch.cat([norm(i, [.485, .456, .406], [.229, .224, .225]) for i in imgs[name]])
        f = dino.forward_features(x)['x_norm_patchtokens']; W, H = SIZES[name]
        out[name] = f.reshape(len(x), H // 14, W // 14, -1).permute(0, 3, 1, 2)
    x = torch.cat([norm(i, [.5] * 3, [.5] * 3) for i in imgs['siglip2']])
    f = sig(pixel_values=x, interpolate_pos_encoding=True).last_hidden_state; W, H = SIZES['siglip2']
    out['siglip2'] = f.reshape(len(x), H // 16, W // 16, -1).permute(0, 3, 1, 2)
    x = torch.cat([norm(i, [.48145466, .4578275, .40821073], [.26862954, .26130258, .27577711]) for i in imgs['clip']])
    f = clip(pixel_values=x, interpolate_pos_encoding=True).last_hidden_state[:, 1:]; W, H = SIZES['clip']
    out['clip'] = f.reshape(len(x), H // 14, W // 14, -1).permute(0, 3, 1, 2)
    return {k: v.half().cpu().numpy() for k, v in out.items()}


def main(scene):
    rows = [json.loads(l) for l in open(ROOT / f'outputs/surface_sampling_gt_pi3x/full/shards/{scene}/manifest.jsonl')]
    for k in list(SIZES) + ['heat']: (OUT / k).mkdir(parents=True, exist_ok=True)
    models = build(); t0 = time.time(); checks = []
    for n, r in enumerate(rows):
        name = r['sample_id'].replace('/', '__') + '.npz'
        if all((OUT / k / name).exists() for k in list(SIZES) + ['heat']): continue
        imgs = {k: [] for k in SIZES}; canon, boxes, head = [], [], []
        for view in r['views']:
            raw = cv2.cvtColor(cv2.imread(view['image'], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            for k, (W, H) in SIZES.items(): imgs[k].append(scaled_undistort(raw, view, W, H))
            K = canonical_camera(view, 448); dist = np.asarray(view['distortion'], np.float64)
            canon.append(Image.fromarray(cv2.undistort(cv2.resize(raw, (448, 448), interpolation=cv2.INTER_AREA), K, dist if dist.size else np.zeros(5), None, K)))
            if view['head_bbox_xyxy'] is None: boxes.append(None); head.append(False); continue
            x1, y1, x2, y2 = view['head_bbox_xyxy']; c = undistort_pixel(np.array([[x1, y1], [x2, y1], [x1, y2], [x2, y2]]), view, K)
            boxes.append(np.clip(np.r_[c.min(0), c.max(0)] / 448, 0, 1).tolist()); head.append(True)
        feats = encode(models, imgs)
        out, _ = models[3].infer(canon, boxes)
        heat = np.stack([h[0].float().cpu().numpy() for h in out['heatmap']]).astype(np.float16)
        mask = np.array(head)
        for k, v in feats.items(): np.savez(OUT / k / name, semantic=v)
        np.savez(OUT / 'heat' / name, heatmap=heat * mask[:, None, None], head=mask, inout=np.array([float(p[0]) for p in out['inout']], np.float32))
        with np.load(r['feature_cache_path']) as f:  # consistency with cached Gaze-LLE argmax (head views only)
            puv = f['pseudo_uv']
        am = np.array([[(np.unravel_index(np.argmax(h), h.shape)[1] + .5) / 64, (np.unravel_index(np.argmax(h), h.shape)[0] + .5) / 64] for h in heat.astype(np.float32)])
        checks.append(float(np.abs(am[mask] - puv[mask]).max()) if mask.any() else 0.)
        if n % 50 == 0: print(scene, n, r['sample_id'], f'{time.time() - t0:.0f}s', 'max argmax diff so far', max(checks), flush=True)
    (OUT / f'extract_{scene}.json').write_text(json.dumps(dict(rows=len(rows), heat_argmax_max_diff_vs_cache=max(checks) if checks else None,
                                                              heat_argmax_mean_diff=float(np.mean(checks)) if checks else None, sizes=SIZES)))


if __name__ == '__main__':
    main(sys.argv[1])
