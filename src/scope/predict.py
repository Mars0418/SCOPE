"""Run SCOPE on one prepared frame, using the paper's global mean decoder."""
import argparse
import json

import numpy as np
import torch

from .model import SCOPE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frame", help="Unbatched input tensors in a NumPy archive")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    model = SCOPE()
    weights = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(weights.get("state_dict", weights), strict=True)
    model.to(args.device).eval()
    with np.load(args.frame, allow_pickle=False) as arrays:
        batch = {k: torch.as_tensor(arrays[k], device=args.device)[None] for k in arrays.files}
    with torch.inference_mode():
        output = model(batch)
    fields = {"point_xyz": "gaze_xyz_m", "direction": "gaze_direction",
              "auxiliary_direction": "auxiliary_direction", "view_uv": "reprojected_uv"}
    print(json.dumps({name: output[key][0].tolist() for name, key in fields.items()}, allow_nan=False))


if __name__ == "__main__":
    main()
