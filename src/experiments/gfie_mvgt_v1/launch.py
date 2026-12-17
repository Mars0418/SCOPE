"""Audited Slurm launch for GFIE retraining -> MVGT four scene folds.

Only --submit mutates Slurm. Input preparation has its own existing registry.
Every independent fold/seed requests one GPU on gpu03 or gpu07.
"""
import argparse, datetime, json, os, shlex, subprocess, sys
from pathlib import Path
from . import runner, data, model_bridge as bridge

ROOT=data.ROOT;OUT=runner.OUT;PY=ROOT/"envs/selfmvgte/bin/python"
def run(cmd,**kw):return subprocess.check_output([str(x) for x in cmd],text=True,**kw)
def audit():
 d=json.loads(run(["squeue","-u","hanyt22","--json"]))
 return dict(time_utc=runner.utc(),account_jobs=d,
  nodes={n:run(["scontrol","show","node",n]) for n in ("gpu03","gpu07")})
def submit(name,commands,cpus=4,mem="24G",gpu=True,dependencies=(),hours=48):
 lines=["#!/bin/bash","set -euo pipefail",
  "export PYTHONPATH="+str(ROOT/"src"),
  "export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2",
  "export TZ=America/New_York CUBLAS_WORKSPACE_CONFIG=:4096:8",
  "date --iso-8601=seconds","hostname"]
 lines += [shlex.join([str(v) for v in c]) for c in commands]
 scripts=OUT/"slurm";scripts.mkdir(parents=True,exist_ok=True)
 path=scripts/(name+".sbatch");path.write_text("\n".join(lines)+"\n")
 cmd=["sbatch","--parsable","--partition=gpu","--nodelist=gpu03,gpu07",
  "--nodes=1","--ntasks=1",f"--cpus-per-task={cpus}",f"--mem={mem}",
  f"--time={hours}:00:00","--job-name="+name,"--chdir="+str(ROOT/"src"),
  "--output="+str(OUT/"logs"/(name+"_%j.log"))]
 if gpu:cmd+=["--gres=gpu:rtx_5090:1"]
 if dependencies:cmd+=["--dependency=afterok:"+":".join(str(d) for d in dependencies)]
 cmd+=[str(path)];jid=run(cmd).strip().split(";")[0]
 return dict(job_id=jid,name=name,gpu=gpu,requested_nodes=["gpu03","gpu07"],
  dependencies=list(dependencies),command=cmd,submitted_utc=runner.utc())
def main(args):
 OUT.mkdir(parents=True,exist_ok=True);(OUT/"logs").mkdir(exist_ok=True)
 if not args.submit:
  print("Plan: pretrained GFIE architecture (ImageNet both branches) -> freeze -> native GFIE check + GPU preflight -> 4 zero-shot jobs and 8 fine-tuning jobs -> report")
  return
 reg=OUT/"compute_jobs.json"
 if reg.exists():raise RuntimeError("Existing compute_jobs.json; inspect and repair explicit dependencies, do not duplicate")
 if not (Path(__file__).parent/"pretrain_gfie.py").exists():raise RuntimeError("Pretrain entry missing")
 if not (OUT/"data_gfie_official_audit.json").exists():raise RuntimeError("GFIE full data audit missing")
 if not (OUT/"runner_cpu_smoke.json").exists():raise RuntimeError("MVGT integration software smoke missing")
 runner.atomic_json(OUT/"account_before_compute_submit.json",audit())
 jobs=[];registry=dict(status="submitting",created_utc=runner.utc(),policy=runner.POLICY,jobs=jobs)
 def add(*a,**kw):
  j=submit(*a,**kw);jobs.append(j);runner.atomic_json(reg,registry);print(j["name"],j["job_id"],flush=True);return j["job_id"]
 pre=add("GFMV_GFIE_retrain",[[PY,"-m","experiments.gfie_mvgt_v1.pretrain_gfie",
  "--device","cuda","--batch-size","32","--workers","4","--initialization","imagenet_both"]],
  cpus=6,mem="32G",hours=72)
 deps=[pre]
 ds=[OUT/f"data_prepare_s448_shard{i:03}.json" for i in range(4)]
 complete=all(p.exists() and json.loads(p.read_text()).get("status")=="complete" for p in ds)
 if not complete:deps.append(json.loads((OUT/"data_jobs.json").read_text())["job_id"])
 fr=add("GFMV_freeze",[[PY,"-m","experiments.gfie_mvgt_v1.runner","freeze","--device","cpu"]],
  gpu=False,cpus=2,mem="8G",dependencies=deps,hours=1)
 check=add("GFMV_verify",[
  [PY,"-m","experiments.gfie_mvgt_v1.native_check","--device","cuda","--batch-size","16","--workers","4",
   "--skip-auc","--output",OUT/"native_gfie_check"/"reproduced"],
  [PY,"-m","experiments.gfie_mvgt_v1.runner","preflight","--device","cuda","--batch","32"]],
  cpus=6,mem="24G",dependencies=[fr],hours=6)
 tails=[]
 for fold in data.FOLDS:
  tails.append(add("GFMV_zero_"+fold,[[PY,"-m","experiments.gfie_mvgt_v1.runner","zero","--fold",fold]],
   cpus=4,mem="16G",dependencies=[check],hours=6))
  for seed in (42,43):
   tails.append(add(f"GFMV_{fold}_s{seed}",[[PY,"-m","experiments.gfie_mvgt_v1.runner","train","--fold",fold,"--seed",str(seed)]],
    cpus=4,mem="24G",dependencies=[check],hours=48))
 add("GFMV_report",[[PY,"-m","experiments.gfie_mvgt_v1.runner","aggregate"]],gpu=False,cpus=2,mem="4G",dependencies=tails,hours=1)
 registry["status"]="submitted";runner.atomic_json(reg,registry)
 print(run(["squeue","-j",",".join(j["job_id"] for j in jobs),"-o","%.18i %.28j %.9T %.12N %.40R"]))
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--submit",action="store_true");main(p.parse_args())
