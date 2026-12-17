#!/usr/bin/env bash
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:rtx_5090:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --chdir=/mnt/gpu09/disk1/zhuzhenghan/3DCVGTE/src
set -euo pipefail
PROJECT=/mnt/gpu09/disk1/zhuzhenghan/3DCVGTE
GROUP="$1"
COMPARISON="$2"
OUTPUT="$3"
export PYTHONPATH="$PROJECT/src"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
PYTHON="$PROJECT/envs/selfmvgte/bin/python"
"$PYTHON" -m cvgte.cli smoke-real --comparison "$COMPARISON" --source "$GROUP" --device cuda --steps 12
"$PYTHON" -m cvgte.cli train --comparison "$COMPARISON" --source "$GROUP" --output "$OUTPUT" --device cuda
