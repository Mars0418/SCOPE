from functools import partial
import sys

import cv2
import numpy as np
import torch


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
        if args.retinaface:
            from ..datasets.eyes import RetinaFaceEyes
            self.eyes = RetinaFaceEyes(args.retinaface, args.device)
        self.pi = None
        if args.pi3x:
            from pi3.models.pi3x import Pi3X
            from safetensors.torch import load_file
            self.pi = Pi3X(use_multimodal=True)
            self.pi.load_state_dict(load_file(str(args.pi3x)))
            self.pi.eval().cuda()

    @torch.inference_mode()
    def __call__(self, images, views, height, originals):
        crops = [self.crop({'images': [im.copy()], 'head_bbox': [v.get('undistorted_box', v['head_bbox_xyxy'])]})['images']
                 for im, v in zip(images, views) if v.get('head_bbox_xyxy') is not None]
        if not crops:
            raise ValueError('At least one head box is required')
        raw = self.gat(torch.stack(crops).to(self.device))['gaze'][:, 0].float().cpu().numpy()
        semantic = []
        for image, view in zip(originals, views):
            rgb = resize_rgb(image, view, 512, height)
            x = torch.from_numpy(rgb).float().permute(2, 0, 1)[None].to(self.device) / 255
            tokens = self.sig(pixel_values=(x - .5) / .5, interpolate_pos_encoding=True).last_hidden_state
            semantic.append(tokens.reshape(height // 16, 32, 1152).permute(2, 0, 1).half().cpu().numpy())
        return raw, np.stack(semantic)




def resize_rgb(image, view, width, height):
    rgb = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    dist = view.get('calibration', {}).get('rgb_distortion', view['distortion'])
    if not len(dist):
        return rgb
    k = np.diag([width / image.shape[1], height / image.shape[0], 1]) @ view['K']
    return cv2.undistort(rgb, k, np.asarray(dist), None, k)
