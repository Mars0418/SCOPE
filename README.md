<h1 align="center">SCOPE</h1>
<p align="center"><strong>Beyond the Eye of the Beholder: Scene Context and Geometric Priors for 3D Gaze Target Estimation</strong></p>

<p align="center"><a href="https://github.com/Mars0418/SCOPE/releases/download/paper-demo/SCOPE_demo.mp4"><img src="docs/assets/scope-demo-preview.gif" width="800" alt="Preview of the full SCOPE demonstration"></a></p>
<p align="center"><a href="https://github.com/Mars0418/SCOPE/releases/download/paper-demo/SCOPE_demo.mp4"><strong>Download the full demo (MP4)</strong></a> · 3 min 57 s · 1080p</p>

SCOPE estimates where a person is looking in a 3D scene. Starting from an eye position and an initial gaze direction, it samples up to 400 candidate points on observed surfaces. A shared network combines their geometry with visual evidence from the available cameras, scores the candidates and returns a probability-weighted 3D position. This final point can lie between observed surfaces.

[Installation](#installation) · [Run an example](#run-an-example) · [Predict with a checkpoint](#predict-with-a-checkpoint) · [Prepare inputs](docs/inputs.md) · [Code guide](#code-guide)

## Installation

Use Python 3.10 or later. Install a PyTorch build suitable for your CPU or GPU, then install SCOPE from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

The CPU example needs PyTorch, NumPy and SciPy. Install `pip install -e '.[preparation]'` for camera undistortion. Pi3X reconstruction additionally requires the upstream Pi3X package, its trained weights and a CUDA device. The scorer and its training objective do not import the reconstruction backbone.

## Run an example

```bash
python examples/forward.py
```

The example places 12 candidates in front of two calibrated cameras, runs a randomly initialized model on CPU and prints the decoded 3D point and total probability. It exercises the complete scoring path without a dataset download. The preview above shows excerpts from the full paper demo.

## Predict with a checkpoint

```bash
scope-predict frame.npz --checkpoint best_loss.pt --device cpu
```

Supply a prepared frame and a matching trained checkpoint. Use `--device cuda` for GPU scoring. The command prints JSON containing the 3D target, the eye-to-target direction, the auxiliary direction and normalized image projections. The two directions serve different purposes; use the eye-to-target direction for the final point's angular error. Data, trained weights and split-specific preprocessing assets are separate from this code release. [Input fields, shapes and units](docs/inputs.md)

## How the datasets enter the model

| Dataset | Geometry and eye input | Shared prediction |
|---|---|---|
| MVGT | Six calibrated RGB views; Pi3X surfaces aligned to the camera rig; eye estimated from multiple views | Surface candidate distribution and decoded 3D point |
| EgoBody-10 | Calibrated Kinect RGB-D views; aligned measured depth; device pose supplies the eye reference | Same scorer and decoder |
| GFIE | One Kinect RGB-D view; measured depth; annotated eye | Same scorer and decoder |

MVGT needs a reconstruction step because its input to this method is multi-camera RGB. Cross-view consistency checks and voxel merging prepare a surface cloud. The RGB-D paths can construct surfaces from measured depths. Once a frame is prepared, all three datasets use the same inference command.

## Code guide

| File | Start here to understand |
|---|---|
| [Surface candidates](src/scope/geometry/candidates.py) | Eye-relative visibility, directional ray sampling and candidate selection |
| [Head conditioning](src/scope/conditioning.py) | Crop perspective correction, initial gaze fusion and person features |
| [Model](src/scope/model.py) and [attention](src/scope/attention.py) | Visibility-aware view fusion, candidate self-attention and person–candidate interaction |
| [Supervision](src/scope/supervision.py) | Candidate target distribution, auxiliary gaze supervision and in/out loss |
| [Input guide](docs/inputs.md) | Camera conventions, upstream preparation and tensor contract |

## Upstream components

The research pipeline uses [GaT](https://github.com/idiap/gaze3d) for initial gaze, [SigLIP2](https://huggingface.co/google/siglip2-so400m-patch16-512) for visual features and [Pi3X](https://github.com/yyfz/Pi3) for multi-view reconstruction. Obtain the upstream code, weights and datasets under their respective terms.

The [tested dependency versions](environments/core-tested.txt) describe the reference scoring environment. For an existing compatible PyTorch installation, pin the remaining packages with `pip install -c environments/core-tested.txt -e '.[preparation]'`.
