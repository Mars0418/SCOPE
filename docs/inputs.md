# Preparing a frame

All views of a frame describe the same person and instant. Keep their order consistent between feature maps, camera matrices, head inputs and depths. The command-line predictor accepts a NumPy archive without a batch axis; the Python model takes the same arrays with a leading batch axis. The synthetic [two-camera example](../notebooks/SCOPE.ipynb) constructs every field.

| Array | Shape for one frame | Convention |
|---|---|---|
| `query_xyz_m`, `query_mask` | N × 3, N | World-space candidate positions and a boolean support mask |
| `eye_xyz`, `direction_world` | 3 each | Eye and initial gaze in the same world frame as the candidates |
| `scene_scale_m`, `local_frame` | scalar, 3 × 3 | Positive scene scale and the local basis vectors as columns |
| `semantic` | V × 1152 × Hf × Wf | Spatial SigLIP2 patch features for each view |
| `K`, `RT`, `image_hw` | V × 3 × 3, V × 3 × 4, V × 2 | Intrinsics for the image raster, world-to-camera extrinsics and (height, width) |
| `depth_m`, `depth_valid` | V × H × W each | Aligned camera-Z raster and valid pixels |
| `head_uv`, `head_point_valid` | V × 9 × 2, V × 9 | Normalized image coordinates for a 3 × 3 head-box grid and valid samples |
| `head_metadata`, `head_valid` | V × 10, V | Per-view head evidence and presence flag from [conditioning.py](../scope/conditioning.py) |

**Camera padding.** Native readers pack real cameras first and pad to six slots. Only use the first projection for GFIE and the first N projections for N real cameras in EgoBody-10. Padded projections are not additional views.

**Length units.** The scorer returns the same unit as its candidate coordinates. Keep depths, translations, eyes, points and scale consistent. The bundled dataset readers supply centimeters even for keys ending in `_m`. Preserve the dataset convention when reproducing a trained checkpoint. The default surface sampler uses a 15 **centimeter** head exclusion radius.

**From observations to tensors.** For calibrated RGB views, [reconstruction.py](../scope/geometry/reconstruction.py) takes a loaded Pi3X model, images, intrinsics and camera-to-world poses. It rejects low-confidence estimates and depth edges, then aligns the cloud to the calibration. [multiview.py](../scope/geometry/multiview.py) implements cross-view support, voxel merging and nearest-surface depth rasterization. For measured RGB-D, backproject valid depth in its calibrated camera frame and align it to the RGB camera before computing visibility.

Use the frozen head model's raw vectors and their original norms for initial-direction fusion. The fusion function expects the valid-head views in camera order, a training-split magnitude reference, and per-view intrinsics, distortion and head box. The sampler takes a frame ID, eye, direction, search interval, scene scale and the training-split angular spread. It returns the selected points, their cloud indices and selection diagnostics. A frame may yield fewer than 400 points. A scorer call requires at least one supported projection.

**Supervision.** `scope.supervision.make_loss(w_bce)` returns a callable accepting model outputs, labels, model inputs and a direction-loss weight. Labels include `target_xyz`, `target_valid`, `common_localization`, `inout` and `inout_valid`. The objective combines a target distribution on the candidates (Gaussian width 0.05 times scene scale), an auxiliary direction loss and an optional per-view in/out loss. GFIE uses zero in/out loss weight.

For example, a training step on a prepared batch uses the same point scorer as inference:

```python
import torch
from scope import SCOPE
from scope.supervision import make_loss

model = SCOPE().train()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
loss_fn = make_loss(w_bce=1.0)  # Set to 0.0 for GFIE.
optimizer.zero_grad(set_to_none=True)
loss, counts = loss_fn(model(batch), labels, batch, direction_weight=10.0)
if counts["supervised_samples"]:
    loss.backward()
    optimizer.step()
```
