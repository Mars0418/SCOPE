<h1 align="center">SCOPE</h1>
<p align="center"><strong>Beyond the Eye of the Beholder:<br>Scene Context and Geometric Priors for 3D Gaze Target Estimation</strong></p>
<p align="center">Zhenghan Zhu · Yichi Zhang · Bo Wang · Siqi Wu · Shuhua Zhang · Sen Cui · Miao Liu<br><em>Tsinghua University</em></p>

<p align="center">
  <a href="#method">Method</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#model-zoo">Models</a> ·
  <a href="data_prep/README.md">Datasets</a> ·
  <a href="https://colab.research.google.com/github/Mars0418/SCOPE/blob/main/notebooks/SCOPE.ipynb">Colab</a> ·
  <a href="#citation">Citation</a>
</p>

<p align="center">
  <img src="assets/gfie-35.gif" width="32%" alt="A person picking up a parcel">
  <img src="assets/gfie-96.gif" width="32%" alt="A person working at a desk">
  <img src="assets/gfie-99.gif" width="32%" alt="A person arranging books">
</p>

## Method

SCOPE predicts **where a person is looking in 3D** from a single RGB-D image or multiple calibrated views. It samples up to 400 points on observed surfaces around an initial gaze direction. Each point is scored using its position relative to the person and its appearance in the views where it is visible. The final prediction is the probability-weighted mean of the candidate positions.

![SCOPE: from an initial gaze direction to a 3D target](assets/architecture.png)

## Installation

From the repository root, use Python 3.10+ and a PyTorch build for your device:

~~~bash
python -m pip install -e '.[demo,preparation]'
~~~

For raw images, follow the [encoder setup](docs/preparation.md) and [dataset guide](data_prep/README.md). The [Conda environment](environment.yml) includes the encoder dependencies.

## Quick start

Try twelve synthetic scenes in the [notebook](notebooks/SCOPE.ipynb), or run **python demo.py** for a four-scene gallery. These examples use random weights and require no dataset.

For trained inference, extract a [complete package](https://github.com/Mars0418/SCOPE/releases/latest) and [prepare GFIE frames](data_prep/README.md#gfie). From a source checkout, use the first command to fetch the checkpoint with [GitHub CLI](https://cli.github.com/). It verifies existing files offline.

~~~bash
scope-download --dataset gfie --seed 42
scope-predict frames/gfie/test/0000000.npz --checkpoint checkpoints/scope-gfie-official-42.pt
~~~

The predictor returns the 3D target, the direction from the eye to that point, a separate auxiliary direction and normalized image projections. The [input guide](docs/inputs.md) describes coordinate units and camera padding.

## Model zoo

[Download ZIP](https://github.com/Mars0418/SCOPE/releases/latest/download/SCOPE.zip) · [Download tar.gz](https://github.com/Mars0418/SCOPE/releases/latest/download/SCOPE.tar.gz) · [Checksums](https://github.com/Mars0418/SCOPE/releases/latest/download/SHA256SUMS) · [Individual checkpoints](docs/models.md)

| Training → test | 3D distance (m) ↓ | Angle (°) ↓ | Checkpoints | Config |
|:---|---:|---:|:---|:---|
| MVGT | 0.5153 | 8.9513 | [4 folds × 2 seeds](docs/models.md#mvgt) | [MVGT](configs/mvgt.yaml) |
| EgoBody-10 | 0.7783 | 13.8928 | [2 seeds](docs/models.md#egobody-10) | [EgoBody-10](configs/egobody.yaml) |
| GFIE | 0.2019 | 11.3850 | [2 seeds](docs/models.md#gfie) | [GFIE](configs/gfie.yaml) |
| EgoBody-10 → MVGT | 0.5399 | 9.3208 | [4 folds × 2 seeds](docs/models.md#fine-tuning) | [Fine-tuning](configs/egobody-to-mvgt.yaml) |

Results use the original predictions for seeds 42 and 43. MVGT averages the four held-out scenes equally. See [2D metrics and evaluation protocols](docs/evaluation.md#reference-replay) and [raw-input validation](docs/preparation.md#raw-input-parity-check).

## Training and evaluation

With [prepared splits](data_prep/README.md), train and evaluate a GFIE model:

~~~bash
scope-train --config configs/gfie.yaml --train frames/gfie/train --val frames/gfie/val --seed 42 --output runs/gfie-42
scope-evaluate --config configs/gfie.yaml --frames frames/gfie/test --checkpoint runs/gfie-42/best_loss.pt --seed 42 --paper
~~~

[All training recipes](docs/training.md) · [EgoBody-10 construction](data_prep/README.md#egobody-10) · [Baseline evaluators](docs/evaluation.md#baseline-evaluators)

## Citation

~~~bibtex
@misc{zhu_scope,
  title  = {Beyond the Eye of the Beholder: Scene Context and Geometric Priors for {3D} Gaze Target Estimation},
  author = {Zhu, Zhenghan and Zhang, Yichi and Wang, Bo and Wu, Siqi and Zhang, Shuhua and Cui, Sen and Liu, Miao},
  url    = {https://github.com/Mars0418/SCOPE}
}
~~~

## Acknowledgments and license

We thank the authors of [GaT](https://github.com/idiap/gaze3d), [Omnivore](https://github.com/facebookresearch/omnivore), [SigLIP 2](https://huggingface.co/google/siglip2-so400m-patch16-512) and [Pi3X](https://github.com/yyfz/Pi3). Original SCOPE code is licensed under [Apache 2.0](LICENSE). Checkpoints and media are excluded from this license. See [third-party terms](docs/third-party.md).
