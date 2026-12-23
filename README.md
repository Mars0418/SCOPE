<h1 align="center">SCOPE</h1>
<p align="center"><strong>Beyond the Eye of the Beholder: Scene Context and Geometric Priors for 3D Gaze Target Estimation</strong></p>

<p align="center"><a href="https://github.com/Mars0418/SCOPE/releases/download/paper-demo/SCOPE_demo.mp4"><img src="assets/demo.gif" width="800" alt="Preview of the full SCOPE demonstration"></a></p>
<p align="center"><a href="https://github.com/Mars0418/SCOPE/releases/download/paper-demo/SCOPE_demo.mp4"><strong>Download the full demo (MP4)</strong></a> · 3 min 57 s · 1080p</p>

SCOPE estimates where a person is looking in a 3D scene. Starting from an eye position and an initial gaze direction, it samples up to 400 candidate points on observed surfaces. A shared network combines their geometry with visual evidence from the available cameras, scores the candidates and returns a probability-weighted 3D position. This final point can lie between observed surfaces.

[Quick start](#quick-start) · [Models](#trained-models) · [Data preparation](data_prep/README.md) · [Training and evaluation](#training-and-evaluation) · [Citation](#citation)

## Quick start

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Mars0418/SCOPE/blob/main/notebooks/SCOPE.ipynb) [View notebook](notebooks/SCOPE.ipynb)

For a private checkout, sign in with repository access or download the notebook and open it in Colab. The first cell accepts the GitHub source ZIP. No benchmark data is required for the 12 synthetic scenes. They cover one, three and six views with four scenes per setting. The plots visualize eye position, candidate probabilities and the final point. Random weights illustrate the mechanics only.

Use Python 3.10+ and a matching PyTorch installation. [Reference versions](environments/core-tested.txt)

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[demo]'
python assets/examples/forward.py
scope-demo --key mvgt-commons-42 --output gallery.png
~~~

## Trained models

[Complete ZIP](https://github.com/Mars0418/SCOPE/releases/download/scope-v2.2/SCOPE-v2.2.zip) · [Complete tar.gz](https://github.com/Mars0418/SCOPE/releases/download/scope-v2.2/SCOPE-v2.2.tar.gz) · [SHA-256](https://github.com/Mars0418/SCOPE/releases/download/scope-v2.2/SHA256SUMS)

[Raw-input parity check](docs/preparation.md#raw-input-parity-check)

Both complete archives contain source, the [EgoBody-10 builder and split index](data_prep/README.md#egobody-10), experiment configurations and all 20 trained scorer checkpoints in checkpoints/. GitHub's automatic source archives contain the source tree alone. Install the third-party encoders separately for raw RGB or RGB-D input.

Each checkpoint contains only the trainable scorer selected by minimum validation loss. Choose the held-out scene for MVGT. The seed columns link to the [GitHub Release](https://github.com/Mars0418/SCOPE/releases/tag/scope-weights-v1). Access follows repository visibility.

| Dataset | Test protocol | Seed 42 | Seed 43 |
|---|---|---|---|
| MVGT | Commons | [mvgt-commons-42](https://github.com/Mars0418/SCOPE/releases/download/scope-weights-v1/scope-mvgt-commons-42.pt) | [mvgt-commons-43](https://github.com/Mars0418/SCOPE/releases/download/scope-weights-v1/scope-mvgt-commons-43.pt) |
| MVGT | Kitchen | [mvgt-kitchen-42](https://github.com/Mars0418/SCOPE/releases/download/scope-weights-v1/scope-mvgt-kitchen-42.pt) | [mvgt-kitchen-43](https://github.com/Mars0418/SCOPE/releases/download/scope-weights-v1/scope-mvgt-kitchen-43.pt) |
| MVGT | Lab | [mvgt-lab-42](https://github.com/Mars0418/SCOPE/releases/download/scope-weights-v1/scope-mvgt-lab-42.pt) | [mvgt-lab-43](https://github.com/Mars0418/SCOPE/releases/download/scope-weights-v1/scope-mvgt-lab-43.pt) |
| MVGT | Shop | [mvgt-shop-42](https://github.com/Mars0418/SCOPE/releases/download/scope-weights-v1/scope-mvgt-shop-42.pt) | [mvgt-shop-43](https://github.com/Mars0418/SCOPE/releases/download/scope-weights-v1/scope-mvgt-shop-43.pt) |
| EgoBody-10 | wearer10 | [egobody-wearer10-42](https://github.com/Mars0418/SCOPE/releases/download/scope-weights-v1/scope-egobody-wearer10-42.pt) | [egobody-wearer10-43](https://github.com/Mars0418/SCOPE/releases/download/scope-weights-v1/scope-egobody-wearer10-43.pt) |
| GFIE | official | [gfie-official-42](https://github.com/Mars0418/SCOPE/releases/download/scope-weights-v1/scope-gfie-official-42.pt) | [gfie-official-43](https://github.com/Mars0418/SCOPE/releases/download/scope-weights-v1/scope-gfie-official-43.pt) |
| EgoBody-10 → MVGT fine-tuning | Commons | [egobody-to-mvgt-commons-42](https://github.com/Mars0418/SCOPE/releases/download/scope-weights-v1/scope-egobody-to-mvgt-commons-42.pt) | [egobody-to-mvgt-commons-43](https://github.com/Mars0418/SCOPE/releases/download/scope-weights-v1/scope-egobody-to-mvgt-commons-43.pt) |
| EgoBody-10 → MVGT fine-tuning | Kitchen | [egobody-to-mvgt-kitchen-42](https://github.com/Mars0418/SCOPE/releases/download/scope-weights-v1/scope-egobody-to-mvgt-kitchen-42.pt) | [egobody-to-mvgt-kitchen-43](https://github.com/Mars0418/SCOPE/releases/download/scope-weights-v1/scope-egobody-to-mvgt-kitchen-43.pt) |
| EgoBody-10 → MVGT fine-tuning | Lab | [egobody-to-mvgt-lab-42](https://github.com/Mars0418/SCOPE/releases/download/scope-weights-v1/scope-egobody-to-mvgt-lab-42.pt) | [egobody-to-mvgt-lab-43](https://github.com/Mars0418/SCOPE/releases/download/scope-weights-v1/scope-egobody-to-mvgt-lab-43.pt) |
| EgoBody-10 → MVGT fine-tuning | Shop | [egobody-to-mvgt-shop-42](https://github.com/Mars0418/SCOPE/releases/download/scope-weights-v1/scope-egobody-to-mvgt-shop-42.pt) | [egobody-to-mvgt-shop-43](https://github.com/Mars0418/SCOPE/releases/download/scope-weights-v1/scope-egobody-to-mvgt-shop-43.pt) |

### Download and run

Install [GitHub CLI](https://cli.github.com/) and authenticate with an account that has repository access. The downloader verifies each SHA-256 against the [checkpoint index](scope/weights.json). For offline use, save the linked files under their original filenames in checkpoints/.

~~~bash
gh auth login
scope-download --dataset gfie --seed 42
scope-download --dataset mvgt --fold Commons
scope-download --dataset egobody-to-mvgt --fold Commons --seed 42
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

[Dataset preparation](data_prep/README.md) · [Tensor reference](docs/inputs.md) · [Metric definitions and replay](docs/evaluation.md)

| Dataset | Inputs | Configuration |
|---|---|---|
| [MVGT](https://www3.cs.stonybrook.edu/~cvl/multiview_gte.html) | Six RGB views, RetinaFace triangulation and Pi3X | [Four folds](configs/mvgt.yaml) |
| [EgoBody-10](data_prep/README.md#egobody-10) | Local split reconstruction, ray–mesh targets, Kinect depth and proxy head boxes | [Held-out wearers](configs/egobody.yaml) |
| [GFIE](https://sites.google.com/view/gfie/dataset) | Kinect RGB-D, annotated eye and head box | [Official split](configs/gfie.yaml) |
| EgoBody-10 → MVGT | Same-seed EgoBody-10 initialization and a fresh Adam optimizer | [Fine-tuning](configs/egobody-to-mvgt.yaml) |

## Training and evaluation

Install the package in editable mode first. Use a new output directory for each training run. Add --device cuda to run on GPU. The trainer selects the lowest validation loss and stops after ten epochs without improvement in either loss or 3D distance.

~~~bash
python scripts/train.py --config configs/gfie.yaml --train frames/gfie/train --val frames/gfie/val --seed 42 --output runs/gfie-42
python scripts/train.py --config configs/egobody-to-mvgt.yaml --fold Commons --train frames/mvgt/Commons/train --val frames/mvgt/Commons/val --seed 42 --output runs/transfer-42-commons
python scripts/evaluate.py --config configs/gfie.yaml --frames frames/gfie/test --checkpoint runs/gfie-42/best_loss.pt --seed 42 --paper
python scripts/aggregate.py configs/mvgt.yaml docs/reference/mvgt.jsonl
~~~

Use the [evaluation guide](docs/evaluation.md) for baseline depth fallback, ray intersections, per-view AP, and fold and seed aggregation. Reference summaries come from archived predictions. Raw input preparation has been checked on individual frames. Full retraining and full raw-data replay remain unverified.

## Architecture

![SCOPE architecture](assets/architecture.png)

## Code guide

| Module | Purpose |
|---|---|
| [Preparation](scope/prepare.py) and [conditioning](scope/conditioning.py) | GaT, SigLIP2, initial direction fusion and head features |
| [Geometry](scope/geometry) | Reconstruction, visibility, surface sampling and projection |
| [Model](scope/model.py) and [attention](scope/attention.py) | View fusion, candidate context, person–candidate interaction and decoding |
| [Supervision](scope/supervision.py) and [training](scope/runner.py) | Target distributions, optimization and evaluation |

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

SCOPE uses [GaT](https://github.com/idiap/gaze3d), [Omnivore](https://github.com/facebookresearch/omnivore), [SigLIP 2](https://huggingface.co/google/siglip2-so400m-patch16-512) and [Pi3X](https://github.com/yyfz/Pi3). See [third-party terms](THIRD_PARTY.md) and the [Apache License 2.0](LICENSE) for original SCOPE software. SCOPE checkpoints and demo media are separately reserved. Contact the authors for permission to redistribute them.
