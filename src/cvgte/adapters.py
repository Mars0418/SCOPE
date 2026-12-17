"""Offline constructors for original public foundation models.

Requires bootstrap_assets manifest ready states and source commits. No automatic
backbone checkpoint download is permitted through torch.hub constructors.
GaT->OpenCV axis conversion remains an explicit verified configuration input.
"""
import importlib
import json
import os
from pathlib import Path
import sys
from functools import partial
from contextlib import contextmanager


def asset_paths(root, required=None):
    root = Path(root).resolve()
    manifest = json.loads((root / 'outputs/assets/manifest.json').read_text())
    required = list(manifest['assets']) if required is None else required
    pending = [key for key in required if manifest['assets'].get(key, {}).get('status') != 'ready']
    if pending:
        raise RuntimeError(f'Model assets not ready: {pending}')
    return {key: Path(manifest['assets'][key]['path']) for key in required}


@contextmanager
def local_hub_only(vendor):
    import torch
    original = torch.hub.load
    def replacement(repository, model, *args, **kwargs):
        if repository == 'facebookresearch/omnivore':
            kwargs.update(source='local', pretrained=False)
            return original(str(Path(vendor) / 'omnivore'), model, *args, **kwargs)
        raise RuntimeError(f'Implicit torch.hub network construction blocked: {repository}/{model}')
    torch.hub.load = replacement
    try:
        yield original
    finally:
        torch.hub.load = original


class OriginalGazelle:
    def __init__(self, root, device='cuda'):
        import torch
        from torch import nn
        root = Path(root).resolve(); assets = asset_paths(root, ['dino', 'gazelle']); vendor = root / 'src/vendor'
        os.environ['XFORMERS_DISABLED'] = '1'
        sys.path.insert(0, str(vendor / 'gazelle'))
        with local_hub_only(vendor) as local_load:
            dino = local_load(str(vendor / 'dinov2'), 'dinov2_vitl14', source='local', pretrained=False)
        dino.load_state_dict(torch.load(assets['dino'], map_location='cpu', weights_only=True), strict=True)
        class Backbone(nn.Module):
            def __init__(self, model):
                super().__init__(); self.model = model
            def get_dimension(self):
                return self.model.embed_dim
            def get_out_size(self, size):
                return size[0] // 14, size[1] // 14
            def forward(self, images):
                b, _, h, w = images.shape
                result = self.model.forward_features(images)['x_norm_patchtokens']
                return result.reshape(b, h // 14, w // 14, -1).permute(0, 3, 1, 2)
        from gazelle.model import GazeLLE
        from torchvision import transforms
        self.model = GazeLLE(Backbone(dino), inout=True)
        self.model.load_gazelle_state_dict(torch.load(assets['gazelle'], map_location='cpu', weights_only=True))
        self.model.requires_grad_(False).eval().to(device)
        self.transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize([.485, .456, .406], [.229, .224, .225]), transforms.Resize((448, 448))])
        self.device = device

    def infer(self, images, boxes_normalized):
        import torch
        tensor = torch.stack([self.transform(image) for image in images]).to(self.device)
        with torch.inference_mode():
            output = self.model({'images': tensor, 'bboxes': [[box] for box in boxes_normalized]})
            features = self.model.backbone(tensor)
        return output, features


class GaTDirection:
    def __init__(self, root, device='cuda'):
        import torch
        root = Path(root).resolve(); assets = asset_paths(root, ['gat']); vendor = root / 'src/vendor'
        sys.path.insert(0, str(vendor / 'gaze3d'))
        with local_hub_only(vendor):
            from src.models.gat_model import GaT, Swin3D, HeadDict, MLPHead
            self.model = GaT(Swin3D(pretrained=False), HeadDict(['gaze'], [partial(MLPHead, hidden_dim=256, num_layers=1, out_features=3)]))
        checkpoint = torch.load(assets['gat'], map_location='cpu', weights_only=True)
        self.model.load_state_dict(checkpoint['state_dict'], strict=True)
        self.model.requires_grad_(False).eval().to(device)
        from src.data.components.transforms import BboxReshape, ToImage, Crop, Concatenate, ToTensor, Normalize
        from torchvision.transforms import Compose
        self.transform = Compose([BboxReshape(square=True, ratio=-.1), ToImage(), Crop(224), Concatenate(), ToTensor(), Normalize([.485, .456, .406], [.229, .224, .225])])
        self.device = device

    def infer(self, images, boxes):
        import numpy as np
        import torch
        values = []
        for image, bbox in zip(images, boxes):
            sample = self.transform({'images': [np.array(image, copy=True)], 'head_bbox': [bbox]})
            values.append(sample['images'])
        tensor = torch.stack(values).to(self.device)
        with torch.inference_mode():
            gaze = self.model(tensor)['gaze'][:, 0]
        return torch.nn.functional.normalize(gaze, dim=-1)


class MultiViewDepth:
    def __init__(self, root, device='cuda'):
        root = Path(root).resolve(); assets = asset_paths(root, ['da3'])
        sys.path.insert(0, str(root / 'src/vendor/depth-anything-3/src'))
        from depth_anything_3.api import DepthAnything3
        model_directory = assets['da3'].parent
        if not (model_directory / 'config.json').exists():
            raise RuntimeError('DA3 config.json missing; resume bootstrap_assets')
        self.model = DepthAnything3.from_pretrained(str(model_directory)).to(device).eval()

    def infer(self, images, extrinsics, intrinsics):
        # DA3 adjusts/crops resolution; cache returned K, not original K, for depth maps.
        return self.model.inference(images, extrinsics=extrinsics, intrinsics=intrinsics,
                                    process_res=448, export_dir=None, infer_gs=False)
