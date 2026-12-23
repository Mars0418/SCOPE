# Third-party components and data sources

The trained files in the SCOPE release contain only the learned SCOPE scorer tensors. The following upstream projects supply separate code or weights for raw-frame preparation. Consult each upstream notice for the full terms.

| Component | Role | Upstream terms |
|---|---|---|
| [GaT](https://github.com/idiap/gaze3d) · Pierre Vuillecard and Jean-Marc Odobez, CVPR 2025 | Initial gaze from a head crop | Idiap Research Institute, 2025. [Model code](https://github.com/idiap/gaze3d/blob/main/src/models/gat_model.py) and [the Gaze360 + GazeFollow checkpoint](https://github.com/idiap/gaze3d/blob/main/checkpoints/gat_stwsge_gaze360_gf.ckpt.license) specify CC BY-NC 4.0. |
| [Omnivore](https://github.com/facebookresearch/omnivore) | Swin backbone used by GaT | [CC BY-NC 4.0](https://github.com/facebookresearch/omnivore/blob/main/LICENSE) |
| [SigLIP 2 So400m](https://huggingface.co/google/siglip2-so400m-patch16-512) | Frozen image features | Apache 2.0 per model card |
| [Pi3](https://github.com/yyfz/Pi3) and [Pi3X](https://huggingface.co/yyfz233/Pi3X) | Multi-view RGB reconstruction | [BSD 3-Clause for the repository code](https://github.com/yyfz/Pi3/blob/main/LICENSE). The Pi3X model card specifies CC BY-NC 4.0 for the weights. |

The code also uses PyTorch, torchvision, NumPy, SciPy, OpenCV, Matplotlib, Transformers and related packages listed in [pyproject.toml](../pyproject.toml). Install them separately under their own terms.

The [facexlib RetinaFace detector](https://github.com/xinntao/facexlib) supplies optional external model code and parameters for MVGT. The [EgoBody-10 builder](../data_prep/README.md#egobody-10) resolves the selected recordings locally.

Obtain MVGT, GFIE and [EgoBody](https://egobody.ethz.ch/) from the respective providers. The example generator creates synthetic scenes. No downloadable training data, frame archives, calibration collections or frozen feature stores are included. The three preview GIFs show GFIE RGB frames. Dataset and media rights are separate from the software license.
