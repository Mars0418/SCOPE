"""Submit remaining authorized W6/W7 x four folds x seeds42/43. No seed=2 run."""
import sys,json,subprocess,shutil
from pathlib import Path
ROOT=Path("/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project")
sys.path.insert(0,str(ROOT/"src"))
from cvgte import w6_surface_train as w6,w6_seed43_train as s43,w7_person_view_train as w7
from cvgte.training import atomic_json,file_hash
OUT=ROOT/"outputs/W6_W7_two_seeds_v1"
def submit(name,module,args,dependency=None,gpu=False,array=None,script=False):
    log=OUT/"logs";log.mkdir(parents=True,exist_ok=True)
    cmd=["sbatch","--parsable","--partition=gpu","--nodes=1","--ntasks=1","--cpus-per-task=4",
         "--mem="+("32G" if gpu else "12G"),"--time="+("12:00:00" if gpu else "02:00:00"),
         "--job-name="+name,"--chdir="+str(ROOT/"src"),"--output="+str(log/(name+"_%A_%a.log"))]
    if gpu:cmd+=["--gres=gpu:rtx_5090:1"]
    if array:cmd+=["--array="+array]
    if dependency:cmd+=["--dependency=afterok:"+dependency,"--kill-on-invalid-dep=yes"]
    command="export PYTHONPATH="+str(ROOT/"src")+" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 XFORMERS_DISABLED=1; "
    command+=str(ROOT/"envs/selfmvgte/bin/python")+" -u "+(str(ROOT/module) if script else "-m "+module)+" "+args
    jid=subprocess.check_output(cmd+["--wrap",command],text=True).strip().split(";")[0]
    assert jid.isdigit();print("SUBMITTED",name,jid,flush=True);return jid
def snapshot(module):
    module.OUT.mkdir(parents=True,exist_ok=True)
    sources=module.source_hashes()
    sources["src/scripts/launch_w67_two_seeds.py"]=file_hash(Path(__file__))
    sources["src/tests/test_w7_person_view.py"]=file_hash(ROOT/"src/tests/test_w7_person_view.py")
    for rel in sources:
        dst=module.OUT/"source_snapshot"/rel
        assert not dst.exists(),"Do not overwrite existing snapshot"
        dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/rel,dst)
    atomic_json(module.OUT/"source_hashes.json",sources)
def main():
    path=OUT/"jobs.json";jobs=json.loads(path.read_text())
    assert jobs["seeds"]==[42,43] and jobs["W6_seed43"] is None and jobs["W7"] is None
    for f in w6.FOLDS:w6.verify(f,True)
    snapshot(s43);snapshot(w7)
    atomic_json(OUT/"experiment.json",dict(seeds=[42,43],folds=w6.FOLDS,formal_runs=16,
        W6_seed42="resumed preserved checkpoint",abandoned_seed2="code draft only; never submitted",
        fixed_candidate_seed=42,max_concurrent_formal_gpu_jobs=2,
        stage_order="W6 seed42 -> W6 seed43 -> W7 both seeds -> paired report",
        W7_depth_inputs=False,W7_neighbor_layer=False,GT_input=False,
        W7_changes="person-conditioned view scorer plus removal of depth feature/weight/mask",
        split="existing folds/validation participants unchanged"))
    jobs["W6_seed43"]=dict(setup={});jobs["W7"]=dict(setup={})
    atomic_json(path,jobs)
    for f in w6.FOLDS:
        jobs["W6_seed43"]["setup"][f]=submit("W6_s43_setup_"+f,"cvgte.w6_seed43_train","setup --fold "+f)
        atomic_json(path,jobs)
        jobs["W7"]["setup"][f]=submit("W7_setup_"+f,"cvgte.w7_person_view_train","setup --fold "+f)
        atomic_json(path,jobs)
    fold='$(case "$((SLURM_ARRAY_TASK_ID % 4))" in 0) echo Commons;; 1) echo Kitchen;; 2) echo Lab;; 3) echo Shop;; *) exit 2;; esac)'
    deps=[jobs["W6_seed42"]["aggregate"],*jobs["W6_seed43"]["setup"].values()]
    jobs["W6_seed43"]["array"]=submit("W6_s43_train","cvgte.w6_seed43_train","task --fold "+fold,
        dependency=":".join(deps),gpu=True,array="0-3%2");atomic_json(path,jobs)
    jobs["W6_seed43"]["aggregate"]=submit("W6_s43_aggregate","cvgte.w6_seed43_train","aggregate",
        dependency=jobs["W6_seed43"]["array"]);atomic_json(path,jobs)
    seed='$(if [ "$SLURM_ARRAY_TASK_ID" -lt 4 ]; then echo 42; else echo 43; fi)'
    deps=[jobs["W6_seed42"]["aggregate"],jobs["W6_seed43"]["aggregate"],*jobs["W7"]["setup"].values()]
    jobs["W7"]["tasks"]={str(i):dict(fold=f,seed=seed) for i,(seed,f) in enumerate((s,f) for s in (42,43) for f in w6.FOLDS)}
    jobs["W7"]["array"]=submit("W7_train","cvgte.w7_person_view_train","task --fold "+fold+" --seed "+seed,
        dependency=":".join(deps),gpu=True,array="0-7%2");atomic_json(path,jobs)
    jobs["W7"]["aggregate"]={}
    for seed in (42,43):
        jobs["W7"]["aggregate"][str(seed)]=submit("W7_aggregate_s"+str(seed),"cvgte.w7_person_view_train",
            "aggregate --seed "+str(seed),dependency=jobs["W7"]["array"]);atomic_json(path,jobs)
    jobs["paired_report"]=submit("W67_two_seed_report","src/scripts/aggregate_w67_two_seeds.py","",
        dependency=":".join(jobs["W7"]["aggregate"].values()),script=True)
    atomic_json(path,jobs)
    print(json.dumps(jobs),flush=True)
if __name__=="__main__":main()
