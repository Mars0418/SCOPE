# From observations to prepared frames

Install the preparation extras from the repository root. Use a compatible PyTorch and torchvision pair for your device. Our CPU check used PyTorch 2.9.0, torchvision 0.24.0 and Transformers 4.51.3.

~~~bash
python -m pip install -e '.[preparation,encoders,demo]'
git clone https://github.com/idiap/gaze3d.git ../gaze3d
git clone https://github.com/facebookresearch/omnivore.git ../omnivore
git -C ../gaze3d lfs pull --include='checkpoints/gat_stwsge_gaze360_gf.ckpt'
~~~

The GaT checkout needs Git LFS. Supply the actual checkpoint file. SigLIP2 loads from its upstream model ID, or use `--siglip` with a local Transformers snapshot. See [upstream notices](../THIRD_PARTY.md).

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
* For EgoBody-10, supply the device eye reference and aligned RGB camera-Z maps in meters as NumPy arrays. The generic adapter samples these aligned depths. The paper pipeline uses the original Kinect depth grid and calibrated transformations. Raw Kinect PNG files need conversion and alignment first.
* For MVGT, provide six RGB views, the pre-estimated eye and calibration. Omit all depth keys and pass --pi3x with [model.safetensors](https://huggingface.co/yyfz233/Pi3X). Install [Pi3](https://github.com/yyfz/Pi3) so that pi3.models.pi3x is importable. This path requires CUDA with bfloat16 support. Preparation uses camera-center alignment, cross-view support, voxel merging and depth rasterization. Eye detection and triangulation are upstream inputs to this adapter.

## Prepared files

Each frame has a numeric NPZ containing the [model tensors](inputs.md) and a separate JSON containing sample_id and optional labels. The public interfaces for train and evaluate require target_xyz. Labels can also contain target_valid and common_localization booleans. For in/out supervision include inout and inout_valid arrays of length six, padding missing cameras with false validity. Without these arrays the in/out loss is disabled for those views. Inference reads only NPZ tensors.

The prepared-frame evaluator measures final 3D distance and point-derived angle for one split. The loader does not generate official folds, balance scenes or combine seeds. Run MVGT separately per held-out scene and average the four scene means equally for each seed. Report the mean of the two seed metrics. Record frame coverage separately. The commands do not reproduce the paper's 2D metrics or historical per-dataset validation schedules.
