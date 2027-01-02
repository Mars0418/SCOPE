# From observations to prepared frames

Install the preparation extras from the repository root. Use a compatible PyTorch and torchvision pair for your device. Our CPU check used PyTorch 2.9.0, torchvision 0.24.0 and Transformers 4.51.3.

~~~bash
python -m pip install -e '.[preparation,encoders,demo]'
git clone https://github.com/idiap/gaze3d.git ../gaze3d
git clone https://github.com/facebookresearch/omnivore.git ../omnivore
git -C ../gaze3d lfs pull --include='checkpoints/gat_stwsge_gaze360_gf.ckpt'
~~~

The GaT checkout needs Git LFS. Supply the actual checkpoint file. SigLIP2 loads from its upstream model ID, or use `--siglip` with a local Transformers snapshot. See [upstream notices](third-party.md).

## Candidate generation

For the timed Linux implementation, run this command from the repository root after editable installation, before starting Python:

~~~bash
g++ -O3 -shared -fPIC -fno-fast-math -ffp-contract=off scope/geometry/pair_count.cpp -o scope/geometry/pair_count.so
python -c "from scope.geometry.candidates import _native_counter; assert _native_counter is not None"
~~~

Both paths enumerate angular neighbors with SciPy. The C++ kernel stops incrementing each count at the rejection threshold. Without the shared library, NumPy counts all qualifying neighbors and applies the same threshold. Remove the library and restart Python to use NumPy. An incompatible library must be removed or rebuilt.

## Offline MVGT alignment validation

The [MVGT builder](../data_prep/README.md#mvgt) checks the rank of both mean-centered camera layouts (at least 2) and requires a finite, positive similarity scale. Before candidate generation, the [offline verifier](../scope/geometry/validation.py) also requires:

- Camera-center RMS residual divided by the RMS radius of the calibrated camera centers ≤ 0.1.
- Rotation error ≤ 10° for **each** of the six cameras.

The builder records each sample ID and its alignment or rejection reason in `alignment.jsonl`. It skips rejected frames, continues checking the split, and exits with a nonzero status if any alignment failed. Recheck a log without running Pi3X:

~~~bash
scope-verify-alignment frames/mvgt/Commons/test/alignment.jsonl
~~~

For original Pi3X caches, pass a directory of NPZ files containing the scalar JSON field `geometry_alignment_json`. For example, to check all four evaluation scenes together:

~~~bash
scope-verify-alignment path/to/pi3x/cache --expect 2150
~~~

The command reports failures and the maximum accepted residuals. Empty inputs, duplicate IDs, rejected frames or a count mismatch return a nonzero status. The replay checks stored alignment statistics; it does not refit poses or recompute ranks. All 2,150 evaluation frames passed. Older prepared tensor files without alignment diagnostics require fresh MVGT preparation.

The online reconstruction path keeps the rank and scale checks. It does not run the offline residual verifier or write an alignment log.

## GFIE

Point the command at a local dataset containing CameraKinect.npy, test_annotation.txt, rgb/test/scene*/0000.jpg and depth/test/scene*/0000.npy. Keep the original frame numbering. The annotation reader uses the head box and annotated eye for input. Target positions are saved separately for scoring.

~~~bash
scope-prepare --gfie test --root data/GFIE --output frames/gfie/test \
  --gat-source ../gaze3d --omnivore ../omnivore \
  --gat ../gaze3d/checkpoints/gat_stwsge_gaze360_gf.ckpt --limit 4
~~~

Omit the limit to process all rows. Use train and valid with their own output directories for training. Each new output directory must be absent before the command starts. Use --device cuda for GPU encoders. If no usable surface projection exists, preparation raises an error. Keep a record of incomplete frames before reporting coverage.

## Calibrated multi-view inputs

Use the same command with --manifest frames.jsonl in place of --gfie test. Supply one JSON object per synchronized person/frame. Paths are relative to --root. Example field layout for a single RGB-D view follows. Add views in camera order for a multi-camera scene.

~~~json
{"sample_id":"example/0001","eye_cm":[0,0,100],"r0":3.25,"sigma_deg":15,"views":[{"rgb":"color.jpg","depth":"depth.npy","K":[[500,0,320],[0,500,240],[0,0,1]],"RT":[[1,0,0,0],[0,1,0,0],[0,0,1,0]],"head_bbox_xyxy":[280,190,350,290]}],"labels":{"target_xyz":[20,10,180]}}
~~~

* Supply undistorted images of equal dimensions and matching intrinsics. RT maps world coordinates to camera coordinates with translation in centimeters. Eye and target coordinates use centimeters. A missing head box is null. At least one camera must see the head.
* The illustrative constants above are not fitted values. Use the training split's median raw GaT magnitude for r0 and the fitted half-normal angular spread in degrees for sigma_deg. Keep the original sample ID for deterministic ray sampling.
* For [EgoBody-10](../data_prep/README.md#egobody-10), use the bundled builder and dataset reader directly with the original Kinect PNGs. Only the generic manifest adapter requires pre-aligned RGB camera-Z maps in meters as NumPy arrays.
* For MVGT, provide six RGB views, the pre-estimated eye and calibration. Omit all depth keys and pass --pi3x with [model.safetensors](https://huggingface.co/yyfz233/Pi3X). Install [Pi3](https://github.com/yyfz/Pi3) so that pi3.models.pi3x is importable. This path requires CUDA with bfloat16 support. Preparation uses camera-center alignment, cross-view support, voxel merging and depth rasterization. Eye detection and triangulation are upstream inputs to this adapter.

## Prepared files

Each frame has a numeric NPZ containing the [model tensors](inputs.md) and a separate JSON containing sample_id and optional labels. The public interfaces for train and evaluate require target_xyz. Labels can also contain target_valid and common_localization booleans. For in/out supervision include inout and inout_valid arrays of length six, padding missing cameras with false validity. Without these arrays the in/out loss is disabled for those views. Inference reads only NPZ tensors.

Use [dataset readers](../data_prep/README.md) for native inputs and [paper evaluation](evaluation.md) for metric definitions. The generic manifest requires additional eval_views or gaze_uv fields for paper mode.

## Raw-input parity check

We used seed 42 checkpoints on RTX 4090 GPUs. For each fold, we sampled sorted test IDs with valid historical 3D results using Python's random.Random(42).sample: five frames per MVGT scene and 20 each for EgoBody-10 and GFIE. Both pipelines independently read raw images and measured depth where available and recomputed encoders, geometry and candidates. EgoBody-10 used existing synchronized benchmark labels and calibration. This check starts after benchmark construction.

| Test subset | Frames | Released vs. reference (cm) | Released vs. archived predictions (cm) |
|---|---:|---:|---:|
| MVGT | 20 | 0 | 4.1026 |
| EgoBody-10 | 20 | 0 | 2.4918 |
| GFIE | 20 | 0 | 1.1634 |

Values are mean Euclidean distances **between predictions**, not distances to ground truth. The reference raw pipeline and the released implementation matched exactly on SigLIP2 features at stored precision, rasterized depth, ordered candidates, valid masks, probabilities and decoded points. The archived paper runs used previously prepared inputs. This sample does not establish full-test or cross-hardware equivalence.

Use a fresh process for Pi3X preparation. The encoder setup enables deterministic PyTorch algorithms, disables cuDNN benchmarking and sets a default cuBLAS workspace configuration before CUDA matrix operations. These settings affect the process.
