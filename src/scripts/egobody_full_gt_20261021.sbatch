#!/usr/bin/env bash
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=12:00:00
set -euo pipefail
PROJECT=/mnt/gpu09/disk1/zhuzhenghan/3DCVGTE
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec "$PROJECT/envs/selfmvgte/bin/python" "$PROJECT/src/scripts/egobody_full_gt_20261021.py" recording --index "$SLURM_ARRAY_TASK_ID"
