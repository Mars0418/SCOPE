#!/bin/bash
set -euo pipefail
export PYTHONPATH=/mnt/gpu09/disk1/zhuzhenghan/3DCVGTE/src PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
cd /mnt/gpu09/disk1/zhuzhenghan/3DCVGTE/src
scontrol show job -dd $SLURM_JOB_ID > /mnt/gpu09/disk1/zhuzhenghan/3DCVGTE/outputs/region_recall_v1/logs/alloc_$SLURM_JOB_ID.txt
/mnt/gpu09/disk1/zhuzhenghan/3DCVGTE/envs/selfmvgte/bin/python -u -m experiments.region_recall_v1.diag
