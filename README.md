<h1 align="center">SCOPE</h1>
<p align="center"><strong>Beyond the Eye of the Beholder: Scene Context and Geometric Priors for 3D Gaze Target Estimation</strong></p>

<p align="center"><a href="https://github.com/Mars0418/SCOPE/releases/download/paper-demo/SCOPE_demo.mp4"><img src="docs/assets/scope-demo-preview.gif" width="800" alt="Preview of the full SCOPE demonstration"></a></p>
<p align="center"><a href="https://github.com/Mars0418/SCOPE/releases/download/paper-demo/SCOPE_demo.mp4"><strong>Download the full demo (MP4)</strong></a> · 3 min 57 s · 1080p</p>

SCOPE estimates where a person is looking in a 3D scene. Starting from an eye position and an initial gaze direction, it samples up to 400 candidate points on observed surfaces. A shared network combines their geometry with visual evidence from the available cameras, scores the candidates and returns a probability-weighted 3D position. This final point can lie between observed surfaces.

[Quick start](#quick-start) · [Models](#trained-models) · [Data preparation](docs/preparation.md) · [Training and evaluation](#training-and-evaluation) · [Citation](#citation)

## Quick start

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Mars0418/SCOPE/blob/main/notebooks/SCOPE.ipynb) [View notebook](notebooks/SCOPE.ipynb)

For a private checkout, sign in with repository access or download the notebook and open it in Colab. The first cell accepts the GitHub source ZIP. No benchmark data is required for the 12 synthetic scenes. They cover one, three and six views with four scenes per setting. The plots visualize eye position, candidate probabilities and the final point. Random weights illustrate the mechanics only.

Use Python 3.10+ and a matching PyTorch installation. [Reference versions](environments/core-tested.txt)

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[demo]'
python examples/forward.py
scope-demo --key mvgt-commons-42 --output gallery.png
~~~

## Trained models

Each checkpoint contains only the trainable scorer selected by minimum validation loss. Choose the held-out scene for MVGT. The seed columns link to the [GitHub Release](https://github.com/Mars0418/SCOPE/releases/tag/scope-weights-v1). Access follows repository visibility.

| Dataset | Test protocol | Seed 42 | Seed 43 |
|---|---|---|---|
| MVGT | Commons | [mvgt-commons-42](https://github.com/Mars0418/SCOPE/releases/download/scope-weights-v1/scope-mvgt-commons-42.pt) | [mvgt-commons-43](https://github.com/Mars0418/SCOPE/releases/download/scope-weights-v1/scope-mvgt-commons-43.pt) |
| MVGT | Kitchen | [mvgt-kitchen-42](https://github.com/Mars0418/SCOPE/releases/download/scope-weights-v1/scope-mvgt-kitchen-42.pt) | [mvgt-kitchen-43](https://github.com/Mars0418/SCOPE/releases/download/scope-weights-v1/scope-mvgt-kitchen-43.pt) |
| MVGT | Lab | [mvgt-lab-42](https://github.com/Mars0418/SCOPE/releases/download/scope-weights-v1/scope-mvgt-lab-42.pt) | [mvgt-lab-43](https://github.com/Mars0418/SCOPE/releases/download/scope-weights-v1/scope-mvgt-lab-43.pt) |
| MVGT | Shop | [mvgt-shop-42](https://github.com/Mars0418/SCOPE/releases/download/scope-weights-v1/scope-mvgt-shop-42.pt) | [mvgt-shop-43](https://github.com/Mars0418/SCOPE/releases/download/scope-weights-v1/scope-mvgt-shop-43.pt) |
| EgoBody-10 | wearer10 | [egobody-wearer10-42](https://github.com/Mars0418/SCOPE/releases/download/scope-weights-v1/scope-egobody-wearer10-42.pt) | [egobody-wearer10-43](https://github.com/Mars0418/SCOPE/releases/download/scope-weights-v1/scope-egobody-wearer10-43.pt) |
| GFIE | official | [gfie-official-42](https://github.com/Mars0418/SCOPE/releases/download/scope-weights-v1/scope-gfie-official-42.pt) | [gfie-official-43](https://github.com/Mars0418/SCOPE/releases/download/scope-weights-v1/scope-gfie-official-43.pt) |

### Download and run

Install [GitHub CLI](https://cli.github.com/) and authenticate with an account that has repository access. The downloader verifies each SHA-256 against the [checkpoint index](src/scope/weights.json). For offline use, save the linked files under their original filenames in checkpoints/.

~~~bash
gh auth login
scope-download --dataset gfie --seed 42
scope-download --dataset mvgt --fold Commons
scope-download --dataset all
~~~

The shared inference command accepts [one prepared frame](docs/inputs.md). The returned point uses the input coordinate units. For angular error use the eye-to-point direction, which is separate from the auxiliary direction head.

~~~bash
scope-predict frames/gfie/test/0000000.npz --checkpoint checkpoints/scope-gfie-official-42.pt
scope-demo --key gfie-official-42 --frames frames/gfie/test --limit 4
python scripts/sample_frames.py frames/gfie/test --key gfie-official-42 --count 8 --output local.png
~~~

The gallery uses the first frames in filename order. The sampler chooses evenly spaced frames from a local folder. It reads the selected inputs in place. With no frame folder, the gallery uses random weights and synthetic inputs.

### PyTorch Hub

~~~python
import torch
model = torch.hub.load('.', 'scope', source='local', key='egobody-wearer10-42')
~~~

## Data preparation

[Setup and input conventions](docs/preparation.md) · [Tensor reference](docs/inputs.md)

| Dataset | Geometry and person inputs | Entry point |
|---|---|---|
| GFIE | Single Kinect RGB-D view, annotated eye and head box | Official split reader with --gfie |
| MVGT | Calibrated RGB cameras, Pi3X reconstruction and an estimated eye | Calibrated frame manifest with --pi3x |
| EgoBody-10 | Device reference and calibrated RGB-D observations | Frame manifest with aligned depth |

The multi-view interface expects camera calibration, head boxes and an eye estimate. The repository does not bundle the original dataset-specific calibration, detector or split-building pipelines. GFIE can be prepared directly from its official files. See the [input guide](docs/preparation.md) for constraints on reproducing the original experiments.

## Training and evaluation

Prepare independent train, validation and test folders first. The scorer uses Adam, batches of eight and validation-loss selection. The example below trains one GFIE model. Use a fresh output folder for each run. Add --device cuda for GPU execution.

~~~bash
scope-train --dataset gfie --train frames/gfie/train --val frames/gfie/valid --seed 42 --output runs/gfie-42
scope-evaluate --dataset gfie --frames frames/gfie/test --checkpoint runs/gfie-42/best_loss.pt
~~~

The evaluator reports frame counts, 3D distance in centimeters, point-based angular error in degrees and the supervised loss. For MVGT evaluate each held-out scene with its matching checkpoint. Average the four scene means per seed, then average across seeds.

## Code guide

| Module | Purpose |
|---|---|
| [Preparation](src/scope/prepare.py) and [conditioning](src/scope/conditioning.py) | GaT, SigLIP2, initial direction fusion and head features |
| [Geometry](src/scope/geometry) | Reconstruction, visibility, surface sampling and projection |
| [Model](src/scope/model.py) and [attention](src/scope/attention.py) | View fusion, candidate context, person–candidate interaction and decoding |
| [Supervision](src/scope/supervision.py) and [training](src/scope/runner.py) | Target distributions, optimization and evaluation |

Run the CPU checks with `python -m unittest discover -s tests`.

## Citation

For the software, cite the exact revision used in your work.

~~~bibtex
@software{scope_gaze,
  title = {{SCOPE}: Beyond the Eye of the Beholder: Scene Context and Geometric Priors for 3D Gaze Target Estimation},
  url = {https://github.com/Mars0418/SCOPE}
}
~~~

## Acknowledgments and terms

SCOPE uses [GaT](https://github.com/idiap/gaze3d), [Omnivore](https://github.com/facebookresearch/omnivore), [SigLIP 2](https://huggingface.co/google/siglip2-so400m-patch16-512) and [Pi3X](https://github.com/yyfz/Pi3). See [third-party terms](THIRD_PARTY.md) and the [SCOPE rights notice](LICENSE). All rights reserved for the original code and SCOPE checkpoints.
