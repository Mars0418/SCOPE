# Prepare SCOPE inputs

For model inputs, install the [encoder dependencies](../docs/preparation.md). The [EgoBody-10 target builder](#egobody-10) alone needs only NumPy, OpenCV and a C++17 compiler. All examples assume the repository is your current directory. Set these arguments once in Bash. Use a fresh output directory per fold and split.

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

The MVGT builder validates each Pi3X alignment before generating candidates. [Recheck the alignment log](../docs/preparation.md#offline-mvgt-alignment-validation) on CPU:

~~~bash
scope-verify-alignment frames/mvgt/Commons/test/alignment.jsonl
~~~

## EgoBody-10

Where is the headset wearer looking? EgoBody-10 pairs a HoloLens 2 gaze ray with synchronized external Kinect views in ten rooms. The repository includes the [frame selection](egobody10/selection.json.gz), [Python builder](egobody10/build.py) and [C++ ray–mesh intersection code](egobody10/mesh.cpp). Only the original licensed EgoBody archives need to be obtained separately to build the benchmark.

![Ten recording environments, a gaze ray intersecting the reconstructed scene, and split statistics](../assets/egobody-10.png)

| Split | Frames | Camera views | Recordings |
| --- | ---: | ---: | ---: |
| Train | 76,117 | 324,169 | 59 |
| Validation | 17,058 | 63,920 | 19 |
| Test | 31,582 | 121,016 | 26 |
| **Total** | **124,757** | **509,105** | **104** |

All ten rooms occur in each split. The protocol keeps recordings intact and holds out test wearers. Two wearers appear in both training and validation in separate recordings. The identity constraint applies to wearers only. Each frame has three to five synchronized views.

### 1. Obtain EgoBody

Request access through the [official EgoBody website](https://egobody.ethz.ch/) and follow the source dataset terms. Extract the five archives into **datasets/EgoBody/**. Check these relative paths and adjust folder names if needed.

~~~text
kinect_color/<recording>/<camera>/frame_XXXXX.jpg
kinect_depth/<recording>/<camera>/frame_XXXXX.png
egocentric_gaze/<recording>/.../*_head_hand_eye.csv
calibrations/<recording>/cal_trans/holo_to_kinect12.json
kinect_cam_params/kinect_master/IR.json
~~~

Keep the other camera JSON files and transforms in their original subfolders. All sensor files, generated targets and camera parameters stay on your machine.

### 2. Build the benchmark

Run from the repository root on Linux with Python 3.10+ and a C++17 compiler. Use a fresh output directory. This step runs on CPU and does not require model weights.

~~~bash
python -m pip install numpy opencv-python-headless
g++ -O3 -std=c++17 -fPIC -shared data_prep/egobody10/mesh.cpp -o data_prep/egobody10/mesh.so
OPENBLAS_NUM_THREADS=1 python data_prep/egobody10/build.py datasets/EgoBody benchmark
~~~

To build one recording, append the option `--recording` followed by its directory name. To list the selected recordings before processing, run the following snippet from the repository root.

~~~python
from pathlib import Path
import gzip, json
from data_prep.egobody10.build import key

with gzip.open("data_prep/egobody10/selection.json.gz", "rt") as stream:
    index = json.load(stream)
for directory in sorted(Path("datasets/EgoBody/kinect_color").iterdir()):
    group = index.get(key(directory.name))
    if group:
        print(group["split"], directory.name, len(group["frames"]))
~~~

### 3. Read the output

Each of the train, val and test folders contains a JSONL file per recording and a matching camera calibration JSON file. Each line represents one synchronized frame. The RGB and depth paths are relative to the extracted EgoBody root.

~~~python
from pathlib import Path
import json

path = next(Path("benchmark/test").glob("*.jsonl"))
with path.open() as stream:
    frame = json.loads(next(stream))
print(frame["sample_id"], frame["eye_master_m"], frame["target_xyz_m"])
print(frame["exo_rgb_members"])
~~~

### Target construction

The selection index fixes recording membership, frame numbers, synchronized gaze row keys and camera masks. It uses truncated SHA-256 keys for recording names and recording–timestamp pairs. The script matches these keys against local files. This reproduces the selected frames without rerunning the original filtering stage.

The head pose translation is an eye proxy. We transform it and the unit gaze direction into the master Kinect RGB frame. For each selected camera we convert depth to meters (scale 0.000125), keep depths from 0.1 to 8 m, and triangulate neighboring pixels. We discard triangles with an edge longer than 5 cm. The closest ray intersection from 0.1 to 8 m across cameras gives the target. The output contains the 3D task fields. The [dataset reader](../scope/datasets/egobody.py) adds per-view labels and proxy boxes in the next step. The released builder uses a 0.10 m minimum intersection range; the supplement describes 0.15 m. Use the supplied index for exact split membership.

### 4. Verify splits and prepare model inputs

After building all 104 recordings, export the **egobody-wearer-holdout-10room-v1** manifest. This checks split counts, duplicate IDs, recording assignments and test-wearer isolation. The output lists local sample IDs, recording assignments and wearer IDs. Keep it with your local benchmark.

~~~bash
python data_prep/egobody_manifest.py benchmark manifests.json
~~~

For model inputs, install the encoder dependencies and set the Bash array at the top of this page. The reader projects a 37.5 cm proxy head box at the device position with eye anchor (0.5, 0.4), processes native Kinect depth and generates per-camera labels. It reads the benchmark directory directly. A partial build is suitable for inspection only.

~~~bash
python data_prep/prepare_egobody.py --root datasets/EgoBody --builder benchmark --config configs/egobody.yaml --split test --output frames/egobody/test "${common[@]}"
~~~

Repeat with train and val, changing both split and output directory. See [evaluation](../docs/evaluation.md) for scoring and coverage.

### Validation and attribution

We checked the recording, split, frame number, gaze timestamp key and camera mask against the reference labels for all 124,757 frames. Six sample reconstructions used measured depth and calibration with gaze inputs reconstructed from saved rays and device positions. They matched the reference targets within 0.00001 m. End-to-end reconstruction from all original archives remains unverified.

Source dataset: Zhang et al., *EgoBody: Human Body Shape and Motion of Interacting People from Head-Mounted Devices*, ECCV 2022. Please cite EgoBody when using the recordings.
