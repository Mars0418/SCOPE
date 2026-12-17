# CVGTE research code

This repository contains the source code and lightweight environment specifications for the CVGTE 3D gaze target estimation project.

Large datasets, feature caches, model weights, checkpoints, predictions, logs and experiment outputs stay on the research server and are excluded from this repository.

## Layout

- `src/` contains the reusable Python package and configuration files.
- `current_pipeline/` contains the validated raw RGB and depth inference pipeline.
- `package/` contains the Python package metadata and runtime dependency specification.
- `runtime_versions.json` records the tested runtime versions.
- `environment_manifest.json` records the environment manifest used on the server.

## Server setup

Use the project environment on the research server. The repository does not download datasets or model weights automatically.

```bash
python -m venv .venv
. .venv/bin/activate
pip install -e package
pip install -r package/requirements-runtime.txt
```

GPU packages such as PyTorch should follow the CUDA and driver versions documented by the target server. Do not commit credentials, datasets, model weights or experiment outputs.

## Current inference entry

The server wrapper invokes `current_pipeline/scope_raw.py`. Dataset paths and model paths are supplied by the server project configuration and are intentionally excluded from this repository.
