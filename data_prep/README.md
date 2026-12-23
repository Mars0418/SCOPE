# Prepare SCOPE inputs

Install the [encoder dependencies](../docs/preparation.md) first. All examples assume the repository is your current directory. Set these arguments once in Bash. Use a fresh output directory per fold and split.

~~~bash
common=(--gat-source ../gaze3d --omnivore ../omnivore --gat ../gaze3d/checkpoints/gat_stwsge_gaze360_gf.ckpt --device cuda)
~~~

## GFIE

Extract the [official release](https://sites.google.com/view/gfie/dataset). The reader maps val to the source valid split.

~~~bash
python data_prep/prepare_gfie.py --root datasets/GFIE --split test --output frames/gfie/test "${common[@]}"
~~~

## MVGT

Extract [MVGT](https://www3.cs.stonybrook.edu/~cvl/multiview_gte.html) with Data and Annotations under the same directory. Install [Pi3](https://github.com/yyfz/Pi3) and obtain [Pi3X](https://huggingface.co/yyfz233/Pi3X) and the facexlib ResNet-50 RetinaFace weights. Use a CUDA device with BF16 support. The loader resolves calibration changes, triangulates the selected participant's eyes with head-box fallback, and saves the original distorted-camera labels for evaluation. Repeat for Commons, Kitchen, Lab and Shop. Each fold has its own training statistics.

~~~bash
python data_prep/prepare_mvgt.py --root datasets/MVGT --config configs/mvgt.yaml --fold Commons --split test --pi3x models/pi3x/model.safetensors --retinaface models/detection_Resnet50_Final.pth --output frames/mvgt/Commons/test "${common[@]}"
~~~

## EgoBody-10

Follow the [EgoBody-10 builder](https://huggingface.co/datasets/MarsZZH/EgoBody-10/tree/a9622c99eb9458d6d7cbfcff76dc2ba2528d6746) with your licensed [EgoBody](https://egobody.ethz.ch/) recordings. The builder supplies the selected frame list, synchronization keys, calibration and ray–mesh targets. The following commands resolve the local sample IDs, recording assignments and wearer lists, check test-wearer isolation, project a 37.5 cm proxy box at the device position with eye anchor (0.5, 0.4), and prepare measured depth and per-camera labels. The first command expects all 104 recordings. The second also accepts a partial build for inspection.

~~~bash
python data_prep/egobody_manifest.py benchmark manifests.json
python data_prep/prepare_egobody.py --root datasets/EgoBody --builder benchmark --config configs/egobody.yaml --split test --output frames/egobody/test "${common[@]}"
~~~

Use train and val in place of test to prepare supervision. The selected counts are 76,117 / 17,058 / 31,582. The builder uses a 0.10 m minimum intersection range. The supplement describes 0.15 m. Use the released selection for membership. The full raw reconstruction and equivalence of boundary visibility decisions remain unverified.
