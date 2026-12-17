#!/usr/bin/env bash
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:rtx_5090:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --chdir=/mnt/gpu09/disk1/zhuzhenghan/3DCVGTE/src
set -euo pipefail
PROJECT=/mnt/gpu09/disk1/zhuzhenghan/3DCVGTE
export PYTHONPATH="$PROJECT/src"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OPENBLAS_NUM_THREADS=4
export OMP_NUM_THREADS=4
"$PROJECT/envs/selfmvgte/bin/python" -m cvgte.cli --config configs/mvgt_train_raw_v1.json evaluate --manifest "$1" --labels2d "$2" --evaluation-labels "$3" --pseudo-checkpoint "$4" --gt-checkpoint "$5" --output "$6" --device cuda
