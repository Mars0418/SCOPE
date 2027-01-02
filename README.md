<h1 align="center">SCOPE</h1>
<p align="center"><strong>Beyond the Eye of the Beholder:<br>Scene Context and Geometric Priors for 3D Gaze Target Estimation</strong></p>

<p align="center">
  Zhenghan Zhu · Yichi Zhang · Bo Wang · Siqi Wu · Shuhua Zhang · Sen Cui · Miao Liu<br>
  <em>Tsinghua University</em>
</p>

<p align="center">
  <a href="https://colab.research.google.com/github/Mars0418/SCOPE/blob/main/notebooks/SCOPE.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a>
  <a href="https://github.com/Mars0418/SCOPE/releases/latest"><img src="https://img.shields.io/badge/Checkpoints-GitHub_Releases-blue.svg" alt="Checkpoints"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-green.svg" alt="License"></a>
</p>

<p align="center">
  <a href="#overview">Overview</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#models">Models</a> ·
  <a href="#data-preparation">Data Preparation</a> ·
  <a href="#training-and-evaluation">Training &amp; Evaluation</a> ·
  <a href="#citation">Citation</a>
</p>

<p align="center">
  <img src="assets/gfie-35.gif" width="32%" alt="A person picking up a parcel">
  <img src="assets/gfie-96.gif" width="32%" alt="A person working at a desk">
  <img src="assets/gfie-99.gif" width="32%" alt="A person arranging books">
</p>

---

## Overview

**SCOPE** estimates where a person is looking in 3D from a single RGB-D image or multiple calibrated views. It samples points on observed surfaces and scores them using the person's gaze, scene geometry and visual context.

- **One architecture for different camera setups.** Each candidate projects into the calibrated views. A depth test filters out occluded views before the model combines their appearance features.
- **Lightweight scoring.** The scorer has **1.18M parameters** on top of frozen GaT and SigLIP 2 encoders. MVGT also uses frozen Pi3X. With inputs prepared, scoring and decoding take **8.1–8.8 ms** per frame on an RTX 4090 (batch size 1). This excludes image loading, reconstruction, feature extraction and sampling.
- **3D localization and transfer.** SCOPE achieved the lowest 3D distance among the methods compared in our paper on MVGT, EgoBody-10 and GFIE. Without target-domain training, it reached **0.6882 m** on EgoBody-10 → MVGT and **0.2238 m** on GFIE → CAD-120.

<p align="center">
  <img src="assets/architecture.png" alt="SCOPE: from an initial gaze direction to a 3D target" width="100%">
</p>

*Pipeline.* Fuse per-view gaze directions and sample up to 400 points from measured depth or a reconstructed surface. Combine visible appearance with person-centered geometry, then refine scores through candidate self-attention and person–candidate interaction. The final 3D target is the probability-weighted mean of candidate coordinates and can lie between surfaces.

---

## Installation

### 1. Environment Setup

Use Python 3.10+ and a PyTorch build for your device. Start from the extracted [complete package](https://github.com/Mars0418/SCOPE/releases/latest) or clone the repository:

```bash
git clone https://github.com/Mars0418/SCOPE.git
cd SCOPE
```

**Option A — Conda** (includes the encoder dependencies):

```bash
conda env create -f environment.yml
conda activate scope
```

**Option B — pip** (demo, training and evaluation on prepared frames):

```bash
python -m pip install -e '.[demo,preparation]'
```

For the accelerated candidate generator used in timing experiments, [build the optional C++ counter](docs/preparation.md#candidate-generation) after editable installation. Otherwise SCOPE uses NumPy.

### 2. SCOPE Checkpoints

The [complete ZIP](https://github.com/Mars0418/SCOPE/releases/latest/download/SCOPE.zip) and [tar.gz](https://github.com/Mars0418/SCOPE/releases/latest/download/SCOPE.tar.gz) include all 20 trained scorers. Each checkpoint contains only the scorer weights. The frozen encoders are distributed separately.

From a source checkout, use [GitHub CLI](https://cli.github.com/) with repository access to download a specific checkpoint. If the file is already present, the loader verifies it offline.

```bash
# Download a single checkpoint (dataset: gfie | mvgt | egobody | egobody-to-mvgt; seed: 42 | 43)
scope-download --dataset gfie --seed 42
```

See [docs/models.md](docs/models.md) for the full checkpoint list and file naming conventions.

### 3. Third-Party Pretrained Models (For Raw-Image Preparation)

If you are running inference/training from **raw RGB or RGB-D images** (rather than pre-extracted `.npz` frames), SCOPE uses the following frozen upstream models:

| Component | Model | Role in SCOPE | Download / Source |
| :--- | :--- | :--- | :--- |
| **Appearance Encoder** | `SigLIP2-SO400M/16` | Full-image dense semantic patch features (1152-d) | [Hugging Face (`google/siglip2-so400m-patch16-512`)](https://huggingface.co/google/siglip2-so400m-patch16-512) |
| **Initial Gaze Direction** | `GaT` (+ `Omnivore` backbone) | Zero-shot per-view 3D gaze direction prior | [idiap/gaze3d](https://github.com/idiap/gaze3d) · [facebookresearch/omnivore](https://github.com/facebookresearch/omnivore) |
| **3D Scene Reconstruction** | `Pi3X` (calibration-conditioned) | Calibrated multi-view RGB reconstruction on MVGT | [yyfz/Pi3](https://github.com/yyfz/Pi3) · [Hugging Face (`yyfz233/Pi3X`)](https://huggingface.co/yyfz233/Pi3X) |
| **2D Eye Landmarks** | `RetinaFace` (ResNet-50) | MVGT eye triangulation with a `(0.5, 0.4)` head-box fallback | `facexlib` via `encoders`; [separate weights required](data_prep/README.md#mvgt) |

See the [encoder setup](docs/preparation.md) and [dataset-specific commands](data_prep/README.md) for upstream code, weights and input layouts.

---

## Quick Start

### 1. Synthetic Demo (Colab / Jupyter / CLI)

Explore 12 synthetic scenes with one, three or six cameras in the [notebook](notebooks/SCOPE.ipynb). If [Colab](https://colab.research.google.com/github/Mars0418/SCOPE/blob/main/notebooks/SCOPE.ipynb) cannot access the private repository, upload the notebook manually and select the source ZIP when prompted.

To generate a four-scene gallery locally, run:

```bash
python demo.py
```

The demo uses synthetic candidates and random weights to illustrate scoring and decoding. It needs no dataset and skips raw-image preprocessing.

### 2. Trained Inference on Prepared Frames

After downloading a checkpoint and preparing frames (e.g., [GFIE](data_prep/README.md#gfie)), run inference with `scope-predict`:

```bash
scope-download --dataset gfie --seed 42
scope-predict frames/gfie/test/0000000.npz --checkpoint checkpoints/scope-gfie-official-42.pt
```

The command prints JSON with four fields:

| Field | Meaning |
|:---|:---|
| `point_xyz` | Predicted 3D target in the scene coordinate system (centimeters for the bundled readers). |
| `direction` | Unit direction from the eye to the predicted point. |
| `auxiliary_direction` | Separate direction estimate from the person representation. |
| `view_uv` | Normalized image projections. Ignore padded camera slots. |

See [docs/inputs.md](docs/inputs.md) for exact `.npz` schema, coordinate conventions, and camera-slot padding.

---

## Models

The results below average seeds `42` and `43` with validation-loss checkpoint selection and probability-weighted mean decoding over up to 400 candidates. MVGT averages four held-out scenes equally.

| Training → Test | Setting | 3D Dist. (m) ↓ | Angle (°) ↓ | Checkpoints | Config / protocol |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **MVGT → MVGT** | Multi-view RGB (6 cameras, Pi3X) | 0.5153 | 8.9513 | [4 folds × 2 seeds](docs/models.md#mvgt) | [mvgt.yaml](configs/mvgt.yaml) |
| **EgoBody-10 → EgoBody-10** | Multi-view RGB-D (3 or 5 test views) | 0.7783 | 13.8928 | [2 seeds](docs/models.md#egobody-10) | [egobody.yaml](configs/egobody.yaml) |
| **GFIE → GFIE** | Single-view RGB-D (1 camera) | 0.2019 | 11.3850 | [2 seeds](docs/models.md#gfie) | [gfie.yaml](configs/gfie.yaml) |
| **EgoBody-10 → MVGT** *(zero-shot)* | Multi-view RGB | 0.6882 | 12.2865 | [EgoBody-10](docs/models.md#egobody-10) | [Source statistics](docs/evaluation.md#zero-shot-transfer) |
| **EgoBody-10 → MVGT** *(fine-tuned)* | Cross-dataset multi-view | 0.5399 | 9.3208 | [4 folds × 2 seeds](docs/models.md#fine-tuning) | [Fine-tuning](configs/egobody-to-mvgt.yaml) |
| **GFIE → CAD-120** *(zero-shot)* | Single-view RGB-D | 0.2238 | 13.3528 | [GFIE](docs/models.md#gfie) | [Protocol](docs/evaluation.md#zero-shot-transfer) |

See [2D metrics and evaluation protocols](docs/evaluation.md#reference-replay) and [raw-input validation](docs/preparation.md#raw-input-parity-check). Zero-shot rows use the source checkpoints without fine-tuning.

---

## Data Preparation

> **Dataset access.** Obtain the original recordings from their providers under the applicable terms. The EgoBody-10 builder reconstructs the split manifests and targets locally from the supplied selection index.

### 1. Official Dataset Sources

| Benchmark | Modalities & Views | Official Download | Preparation Script |
| :--- | :--- | :--- | :--- |
| **MVGT** | 6 calibrated RGB cameras, 4 scenes (4-fold LOSO) | [MVGT Project Page](https://www3.cs.stonybrook.edu/~cvl/multiview_gte.html) | [`data_prep/prepare_mvgt.py`](data_prep/prepare_mvgt.py) |
| **EgoBody-10** | 3–5 calibrated Kinects + HoloLens 2 gaze (10 rooms, 124,757 frames) | [EgoBody Portal](https://egobody.ethz.ch/) | [Build, verify and prepare](data_prep/README.md#egobody-10) |
| **GFIE** | Single-view Kinect RGB-D (71,779 frames) | [GFIE Dataset Page](https://sites.google.com/view/gfie/dataset) | [`data_prep/prepare_gfie.py`](data_prep/prepare_gfie.py) |
| **CAD-120** *(zero-shot)* | Single-view Kinect RGB-D (1,737 test frames) | [GFIE dataset page](https://sites.google.com/view/gfie/dataset) | [Evaluation only](docs/evaluation.md#zero-shot-transfer); no native reader |

<p align="center">
  <img src="assets/egobody-10.png" alt="Overview of the EgoBody-10 benchmark" width="95%">
</p>

### 2. Preprocessing Commands

Inspect the available options below. Use the dataset-specific scripts in `data_prep/` to build aligned surface clouds, gaze-guided candidates (up to 400), depth buffers for visibility tests, and frozen SigLIP 2 features (full CLI arguments and directory layouts are documented in [`data_prep/README.md`](data_prep/README.md)):

```bash
# 1. GFIE (single-view RGB-D)
python data_prep/prepare_gfie.py --help

# 2. MVGT (6-view RGB + calibration-aligned Pi3X reconstruction)
python data_prep/prepare_mvgt.py --help
scope-verify-alignment --help

# 3. EgoBody-10 (construct wearer-holdout 10-room manifests and prepare multi-Kinect frames)
python data_prep/egobody10/build.py --help
python data_prep/egobody_manifest.py --help
python data_prep/prepare_egobody.py --help
```

---

## Training and Evaluation

All four training configurations use Adam with batch size 8. The learning rate is `1e-4` from scratch and `1e-5` for EgoBody-10 → MVGT fine-tuning. The trainer saves `best_loss.pt` when validation loss improves. Use a new output directory for each run. Add `--device cuda` for GPU execution.

### GFIE (Single-View)
```bash
scope-train \
  --config configs/gfie.yaml \
  --train frames/gfie/train \
  --val frames/gfie/val \
  --seed 42 \
  --output runs/gfie-42

scope-evaluate \
  --config configs/gfie.yaml \
  --frames frames/gfie/test \
  --checkpoint runs/gfie-42/best_loss.pt \
  --seed 42 \
  --paper
```

### EgoBody-10 (Multi-View RGB-D)
```bash
scope-train \
  --config configs/egobody.yaml \
  --train frames/egobody/train \
  --val frames/egobody/val \
  --seed 42 \
  --output runs/egobody-42

scope-evaluate \
  --config configs/egobody.yaml \
  --frames frames/egobody/test \
  --checkpoint runs/egobody-42/best_loss.pt \
  --seed 42 \
  --paper
```

### MVGT (4-Fold LOSO) & EgoBody-10 → MVGT Fine-Tuning
- [Training recipes for all four folds and both seeds](docs/training.md)
- [Evaluation, zero-shot transfer and baseline protocols](docs/evaluation.md)

---

## Repository Structure

```text
SCOPE/
├── assets/               # Architecture figure, EgoBody-10 overview, and demo GIFs
├── configs/              # YAML configs (mvgt, egobody, gfie, egobody-to-mvgt)
├── data_prep/            # Dataset preparation scripts & EgoBody-10 benchmark builder
├── docs/                 # Detailed guides (preparation, inputs, models, training, evaluation)
├── notebooks/            # Interactive Colab/Jupyter demo (SCOPE.ipynb)
├── scope/                # Core package (model, attention, geometry, encoders, runner, CLI)
├── scripts/              # Utility and experiment scripts
├── LICENSE               # Apache 2.0 for the original software
├── demo.py               # Standalone 4-scene synthetic gallery script
├── environment.yml       # Conda environment with encoder dependencies
└── pyproject.toml        # Package metadata and CLI entrypoints (scope-*)
```

---

## Citation

If you find SCOPE or the EgoBody-10 benchmark useful in your research, please consider citing:

```bibtex
@misc{zhu2026scope,
  title  = {Beyond the Eye of the Beholder: Scene Context and Geometric Priors for {3D} Gaze Target Estimation},
  author = {Zhu, Zhenghan and Zhang, Yichi and Wang, Bo and Wu, Siqi and Zhang, Shuhua and Cui, Sen and Liu, Miao},
  year   = {2026},
  url    = {https://github.com/Mars0418/SCOPE}
}
```

---

## Acknowledgments and License

We thank the authors of [GaT](https://github.com/idiap/gaze3d), [Omnivore](https://github.com/facebookresearch/omnivore), [SigLIP 2](https://huggingface.co/google/siglip2-so400m-patch16-512), and [Pi3X](https://github.com/yyfz/Pi3), as well as the creators of the [MVGT](https://www3.cs.stonybrook.edu/~cvl/multiview_gte.html), [EgoBody](https://egobody.ethz.ch/), and [GFIE](https://sites.google.com/view/gfie/dataset) datasets.

Original SCOPE code is licensed under [Apache 2.0](LICENSE). Pretrained checkpoints and media assets are excluded from this license; see [docs/third-party.md](docs/third-party.md) for third-party terms.
