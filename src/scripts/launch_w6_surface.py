"""Exactly four W6 seed42 runs, independent of cancelled W4 jobs."""
import sys,json,subprocess,shutil
from pathlib import Path
ROOT=Path("/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project")
sys.path.insert(0,str(ROOT/"src"))
from cvgte import w6_surface_train as w6
from cvgte.training import atomic_json,file_hash
def submit(name,args,dependency=None,gpu=False,array=None):
    log=w6.OUT/"logs";log.mkdir(parents=True,exist_ok=True)
    cmd=["sbatch","--parsable","--partition=gpu","--nodes=1","--ntasks=1",
        "--cpus-per-task=4","--mem="+("32G" if gpu else "12G"),
        "--time="+("08:00:00" if gpu else "02:00:00"),
        "--job-name="+name,"--chdir="+str(ROOT/"src"),"--output="+str(log/(name+"_%A_%a.log"))]
    if gpu:cmd+=["--gres=gpu:rtx_5090:1"]
    if array:cmd+=["--array="+array]
    if dependency:cmd+=["--dependency=afterok:"+dependency,"--kill-on-invalid-dep=yes"]
    command="export PYTHONPATH="+str(ROOT/"src")+" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 XFORMERS_DISABLED=1; "
    command+=str(ROOT/"envs/selfmvgte/bin/python")+" -u -m cvgte.w6_surface_train "+args
    cmd+=["--wrap",command]
    jid=subprocess.check_output(cmd,text=True).strip().split(";")[0]
    assert jid.isdigit()
    print("SUBMITTED",name,jid,flush=True)
    return jid
def main():
    out=w6.OUT;out.mkdir(parents=True,exist_ok=True)
    manifest=out/"jobs.json"
    assert not manifest.exists(),"Already submitted: inspect jobs.json, do not duplicate"
    for f in w6.FOLDS:w6.w5.verify(f)
    sources=w6.source_hashes()
    sources["src/scripts/launch_w6_surface.py"]=file_hash(Path(__file__))
    sources["src/tests/test_w6_gt3d.py"]=file_hash(ROOT/"src/tests/test_w6_gt3d.py")
    for relative in sources:
        src=ROOT/relative;dst=out/"source_snapshot"/relative
        assert not dst.exists()
        dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
    atomic_json(out/"source_hashes.json",sources)
    atomic_json(out/"experiment.json",dict(status="submitted",policy=w6.POLICY,folds=w6.FOLDS,
        number_of_trainings=4,max_concurrent_gpu_jobs=2,
        authorization="User requested option 2 GT3D candidate probability supervision and no cone depth cutoff; retain established four-fold seed42 scope",
        prior_cancelled_W3_W4="not resumed; no old output overwritten",
        exploration="Architecture selected after inspecting earlier held-out diagnostics; not a fresh blind benchmark"))
    jobs=dict(setup={},training_tasks={str(i):f for i,f in enumerate(w6.FOLDS)})
    atomic_json(manifest,jobs)
    for f in w6.FOLDS:
        jobs["setup"][f]=submit("W6_setup_"+f,"setup --fold "+f)
        atomic_json(manifest,jobs)
    dep=":".join(jobs["setup"].values())
    # Explicit fold mapping, shell array only chooses the pre-registered fold.
    args='task --fold $(case "${SLURM_ARRAY_TASK_ID}" in 0) echo Commons;; 1) echo Kitchen;; 2) echo Lab;; 3) echo Shop;; *) exit 2;; esac)'
    jobs["train_array"]=submit("W6_train",args,dependency=dep,gpu=True,array="0-3%2")
    atomic_json(manifest,jobs)
    jobs["aggregate"]=submit("W6_aggregate","aggregate",dependency=jobs["train_array"])
    atomic_json(manifest,jobs)
    print(json.dumps(jobs),flush=True)
if __name__=="__main__":main()
