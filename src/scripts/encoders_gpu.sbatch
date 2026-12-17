#!/usr/bin/env bash
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:rtx_5090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --chdir=/mnt/gpu09/disk1/zhuzhenghan/3DCVGTE/src
# Feature extraction with the separate encoders env (newer transformers); training env untouched.
set -euo pipefail
PROJECT=/mnt/gpu09/disk1/zhuzhenghan/3DCVGTE
export PYTHONPATH="$PROJECT/src" OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1 XFORMERS_DISABLED=1 TRANSFORMERS_OFFLINE=1
"$PROJECT/envs/encoders/bin/python" "$@"
