"""Submit the locked W3 -> W4 dependency chain. Never resubmit an existing manifest."""
import argparse,json,subprocess,shlex,shutil
from pathlib import Path
ROOT=Path("/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project")
import sys
sys.path.insert(0,str(ROOT/"src"))
from cvgte import w3_candidate_study as w3,w4_sampling_train as w4,w3_sampling as sampler
from cvgte.training import atomic_json,file_hash

def submit(name,module,args="",dependency=None,array=None,gpu=False,time="06:00:00"):
    destination=w4.OUT if module.endswith("w4_sampling_train") else w3.OUT
    logs=destination/"logs";logs.mkdir(parents=True,exist_ok=True)
    cmd=["sbatch","--parsable","--partition=gpu","--nodes=1","--ntasks=1",
         "--cpus-per-task=6","--mem=32G","--time="+time,"--job-name="+name,
         "--chdir="+str(ROOT/"src"),"--output="+str(logs/(name+"_%A_%a.log"))]
    if gpu:cmd+=["--gres=gpu:rtx_5090:1"]
    if dependency:cmd+=["--dependency=afterok:"+dependency,"--kill-on-invalid-dep=yes"]
    if array:cmd+=["--array="+array]
    environment="export PYTHONPATH="+str(ROOT/"src")+" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 HF_HUB_OFFLINE=1 XFORMERS_DISABLED=1; "
    python=shlex.quote(str(ROOT/"envs/selfmvgte/bin/python"))
    command=environment+python+" -m "+module+" "+args
    cmd+=["--wrap",command]
    result=subprocess.check_output(cmd,text=True).strip().split(";")[0]
    if not result.isdigit():raise RuntimeError("unexpected sbatch response "+result)
    print("SUBMITTED",name,result,flush=True);return result

def main():
    p=argparse.ArgumentParser();p.add_argument("--include-w4",action="store_true");a=p.parse_args()
    manifest=w3.OUT/"jobs.json"
    if manifest.exists():raise RuntimeError("Already submitted: inspect jobs.json, do not duplicate")
    for out in (w3.OUT,w4.OUT):
        out.mkdir(parents=True,exist_ok=True)
        snapshot=out/"source_snapshot";snapshot.mkdir(exist_ok=True)
        sources=w3.SOURCES+["w2_adaptive_cone.py","w_series.py","model.py","training.py",
                            "semantic_study.py","direction_swap_experiment.py","sampling.py"]
        hashes={}
        for source in sources:
            src=ROOT/"src/cvgte"/source;dst=snapshot/source
            if dst.exists():raise RuntimeError("snapshot already exists "+str(dst))
            shutil.copy2(src,dst);hashes[source]=file_hash(src)
        atomic_json(out/"source_hashes.json",hashes)
    atomic_json(w3.OUT/"config.json",dict(ratios=sampler.RATIOS,budget=1200,seed=42,folds=w3.FOLDS,
        base="W2_adaptive_cone_s2_v1",new_network=False,GT_in_candidates=False,
        surface_voxel_fraction=sampler.VOXEL_FRACTION,
        sampling="uniform cone volume + voxel-balanced existing Pi3X cloud; surface shortage explicitly filled by volume",
        selection="none; fixed five ratios before diagnosis"))
    atomic_json(w4.OUT/"experiment.json",dict(status="submitted_dependency" if a.include_w4 else "prepared_not_submitted",
        tasks=[dict(fold=f,variant=v) for f,v in w4.TASKS],seed=42,trainings=len(w4.TASKS),
        decoders=w4.METHODS,max_concurrent_gpu_jobs=2,initialization="S2/W1/W2 identical seed42 init, not fine-tuned",
        loss="unchanged GT2D + ROI + surface KL10 + inout BCE",
        dependency="all four W3 setup/diagnostics and aggregation succeed",
        selection="no ratio chosen by 3D/test coverage; all five trained",
        authorisation="User requested start W3 and W4; five-ratio full comparison described in chat"))
    jobs=dict(W3={},W4={})
    atomic_json(manifest,jobs)
    for fold in w3.FOLDS:
        job=submit("W3_"+fold,"cvgte.w3_candidate_study","run --fold "+fold)
        jobs["W3"][fold]=job;atomic_json(manifest,jobs)
    deps=":".join(jobs["W3"].values())
    jobs["W3_aggregate"]=submit("W3_aggregate","cvgte.w3_candidate_study","aggregate",dependency=deps,time="00:30:00")
    atomic_json(manifest,jobs)
    if a.include_w4:
        jobs["W4_array"]=submit("W4_sampling","cvgte.w4_sampling_train","task --index ${SLURM_ARRAY_TASK_ID}",
            dependency=jobs["W3_aggregate"],array="0-19%2",gpu=True,time="08:00:00")
        jobs["W4_aggregate"]=submit("W4_aggregate","cvgte.w4_sampling_train","aggregate",
            dependency=jobs["W4_array"],time="00:30:00")
        jobs["W4"]={str(i):dict(fold=f,variant=v) for i,(f,v) in enumerate(w4.TASKS)}
    atomic_json(manifest,jobs);atomic_json(w4.OUT/"jobs.json",jobs)
    print(json.dumps(jobs),flush=True)
if __name__=="__main__":main()
