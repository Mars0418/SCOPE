"""A synthetic two-camera scene. Run on CPU with no downloads."""
import torch

from scope import SCOPE
from scope.demo import synthetic as example_frame

if __name__ == "__main__":
    torch.manual_seed(42)
    batch = {k: v[None] for k, v in example_frame().items()}
    with torch.inference_mode():
        prediction = SCOPE().eval()(batch)
    print("3D point in scene coordinates:", prediction["gaze_xyz_m"][0].tolist())
    print("Total candidate probability:", prediction["probabilities"].sum().item())
