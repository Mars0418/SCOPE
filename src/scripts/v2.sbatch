#!/usr/bin/env bash
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:rtx_5090:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --chdir=/mnt/gpu09/disk1/zhuzhenghan/3DCVGTE/src
set -euo pipefail
PROJECT=/mnt/gpu09/disk1/zhuzhenghan/3DCVGTE
export PYTHONPATH="$PROJECT/src"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=6
export OPENBLAS_NUM_THREADS=6
export MKL_NUM_THREADS=6
export HF_HUB_OFFLINE=1
export XFORMERS_DISABLED=1
PYTHON="$PROJECT/envs/selfmvgte/bin/python"
"$PYTHON" "$@"
