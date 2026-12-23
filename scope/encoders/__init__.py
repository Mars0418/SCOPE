"""Frozen gaze, appearance and reconstruction encoders."""

import os
import sys
from functools import partial

import cv2
import numpy as np
import torch


class Encoders:
    def __init__(self, args):
        if args.pi3x:
            # Match the calibrated reconstruction run before the first CUDA matmul.
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            torch.use_deterministic_algorithms(True)
        from torchvision.transforms import Compose
        from transformers import AutoModel

        sys.path.insert(0, str(args.gat_source.resolve()))
        from src.data.components.transforms import BboxReshape, Concatenate, Normalize, ToTensor
        from src.models.gat_model import GaT, HeadDict, MLPHead, Swin3D

        self.device = args.device
        head = partial(MLPHead, hidden_dim=256, num_layers=1, out_features=3)
        if args.omnivore:
            encoder = Swin3D.__new__(Swin3D)
            torch.nn.Module.__init__(encoder)
            encoder.encoder = torch.hub.load(
                str(args.omnivore), "omnivore_swinT", source="local", pretrained=False
            ).trunk
            encoder.output_features = encoder.encoder.num_features
        else:
            encoder = Swin3D(pretrained=False)
        self.gat = GaT(encoder, HeadDict(["gaze"], [head]))
        self.gat.load_state_dict(
            torch.load(args.gat, map_location="cpu", weights_only=True)["state_dict"]
        )
        self.gat.eval().to(self.device)
        self.reshape = BboxReshape(square=True, ratio=-0.1)
        self.normalize = Compose(
            [Concatenate(), ToTensor(), Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
        )
        self.sig = (
            AutoModel.from_pretrained(args.siglip, torch_dtype=torch.float32)
            .vision_model.eval()
            .to(self.device)
        )
        if args.retinaface:
            from ..datasets.eyes import RetinaFaceEyes

            self.eyes = RetinaFaceEyes(args.retinaface, args.device)
        self.pi = None
        if args.pi3x:
            from pi3.models.pi3x import Pi3X
            from safetensors.torch import load_file

            self.pi = Pi3X(use_multimodal=True)
            self.pi.load_state_dict(load_file(str(args.pi3x)))
            self.pi.requires_grad_(False).eval().cuda()

    def head_crop(self, image, box):
        """Match the integer crop, zero padding and antialiasing used by GaT."""
        from torchvision.ops import box_convert
        from torchvision.transforms.v2 import functional as tf

        sample = self.reshape({"head_bbox": [np.asarray(box).tolist()]})
        rect = box_convert(sample["head_bbox"], in_fmt="xyxy", out_fmt="xywh")
        x, y, w, h = map(int, rect.to(torch.int16)[0])
        if min(w, h) <= 0:
            raise ValueError("Empty head crop")
        crop = np.zeros((h, w, 3), np.uint8)
        left, top = max(0, x), max(0, y)
        right, bottom = min(x + w, image.shape[1]), min(y + h, image.shape[0])
        if left < right and top < bottom:
            crop[top - y : bottom - y, left - x : right - x] = image[top:bottom, left:right]
        resized = tf.resize(tf.to_image(crop), [224, 224], antialias=True)
        return self.normalize({"images": [resized]})["images"]

    @torch.inference_mode()
    def __call__(self, images, views, height, originals):
        crops = [
            self.head_crop(im, v.get("undistorted_box", v["head_bbox_xyxy"]))
            for im, v in zip(images, views)
            if v.get("head_bbox_xyxy") is not None
        ]
        if not crops:
            raise ValueError("At least one head box is required")
        raw = self.gat(torch.stack(crops).to(self.device))["gaze"][:, 0].float().cpu().numpy()
        semantic = []
        for image, view in zip(originals, views):
            rgb = resize_rgb(image, view, 512, height)
            x = torch.from_numpy(rgb).float().permute(2, 0, 1)[None].to(self.device)
            # Preserve the reference rounding order before FP16 feature storage.
            x = (x / 255 - 0.5) / 0.5 if len(views) == 1 else x / 127.5 - 1
            tokens = self.sig(pixel_values=x, interpolate_pos_encoding=True).last_hidden_state
            semantic.append(
                tokens.reshape(height // 16, 32, 1152).permute(2, 0, 1).half().cpu().numpy()
            )
        return raw, np.stack(semantic)


def resize_rgb(image, view, width, height):
    rgb = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    dist = view.get("calibration", {}).get("rgb_distortion", view["distortion"])
    if not len(dist):
        return rgb
    k = np.diag([width / image.shape[1], height / image.shape[0], 1]) @ view["K"]
    return undistort(rgb, k, dist)


def undistort(rgb, k, distortion):
    maps = cv2.initUndistortRectifyMap(
        k, np.asarray(distortion, float), None, k, rgb.shape[1::-1], cv2.CV_16SC2
    )
    return cv2.remap(rgb, *maps, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
