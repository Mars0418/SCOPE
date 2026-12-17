#!/usr/bin/env bash
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:rtx_5090:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=16:00:00
#SBATCH --chdir=/mnt/gpu09/disk1/zhuzhenghan/3DCVGTE/src
# Usage: sbatch direction_swap.sbatch -m cvgte.direction_swap_experiment <stage> [--fold F] [--variant V]
set -euo pipefail
PROJECT=/mnt/gpu09/disk1/zhuzhenghan/3DCVGTE
export PYTHONPATH="$PROJECT/src" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6 HF_HUB_OFFLINE=1 XFORMERS_DISABLED=1
"$PROJECT/envs/selfmvgte/bin/python" "$@"
