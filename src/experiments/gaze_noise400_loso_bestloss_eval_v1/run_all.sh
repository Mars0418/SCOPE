#!/bin/bash
set -e
ROOT=/mnt/gpu09/disk1/zhuzhenghan/3DCVGTE
export PYTHONPATH=$ROOT/src OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 XFORMERS_DISABLED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
cd $ROOT/src
nvidia-smi --query-gpu=index,uuid --format=csv,noheader; echo "SLURM_JOB_GPUS=$SLURM_JOB_GPUS node=$SLURMD_NODENAME"
for f in Commons Kitchen Lab Shop; do for s in 42 43; do
  $ROOT/envs/selfmvgte/bin/python -u -m experiments.gaze_noise400_loso_bestloss_eval_v1.eval $f $s
done; done
$ROOT/envs/selfmvgte/bin/python -u - <<'PY'
import json,statistics as st
O='/mnt/gpu09/disk1/zhuzhenghan/3DCVGTE/outputs/gaze_noise400_loso_v1'
rows=[];per={}
for f in ['Commons','Kitchen','Lab','Shop']:
  for s in [42,43]:
    m=json.load(open(f'{O}/{f}/seed{s}/C0400/evaluation_bestloss/metrics.json'));g=m['metrics']['global_mean']
    rows.append(dict(fold=f,seed=s,epoch=m['epoch'],d3=g['distance_3d']['mean'],ap=g.get('inout_ap')));per.setdefault(s,[]).append(g['distance_3d']['mean'])
macro=[sum(v)/4 for v in per.values()]
out=dict(rows=rows,macro_by_seed=macro,mean=st.mean(macro),pstdev=st.pstdev(macro))
json.dump(out,open(f'{O}/summary_bestloss.json','w'),indent=1);print(json.dumps(out,indent=1))
PY
