"""Idempotent staged launcher; historical jobs/results are never changed."""
import argparse,json,subprocess,shutil,shlex
from pathlib import Path
from cvgte import w55_p95_ablation as a,w8_w1_person_view as b
from cvgte.training import atomic_json,file_hash
R=a.ROOT;OUT=R/"outputs/W55_W8_followup_v1"
MODULES={"W55":a,"W8":b}
def submit(name,command,dependency=None,gpu=False,array=None):
    log=OUT/"logs";log.mkdir(parents=True,exist_ok=True)
    cmd=["sbatch","--parsable","--partition=gpu","--nodes=1","--ntasks=1","--cpus-per-task=4",
         "--mem="+("32G" if gpu else "12G"),"--time="+("12:00:00" if gpu else "02:00:00"),
         "--job-name="+name,"--chdir="+str(R/"src"),"--output="+str(log/(name+"_%A_%a.log"))]
    if gpu:cmd+=["--gres=gpu:rtx_5090:1"]
    if array:cmd+=["--array="+array]
    if dependency:cmd+=["--dependency=afterok:"+dependency,"--kill-on-invalid-dep=yes"]
    pre="set -eu; export PYTHONPATH="+str(R/"src")+" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 XFORMERS_DISABLED=1; "
    jid=subprocess.check_output(cmd+["--wrap",pre+str(R/"envs/selfmvgte/bin/python")+" -u "+command],text=True).strip().split(";")[0]
    assert jid.isdigit();print("SUBMITTED",name,jid,flush=True);return jid
def snapshot(module):
    module.OUT.mkdir(parents=True,exist_ok=True)
    sources=module.source_hashes()
    for n in ("launch_w55_w8.py","aggregate_w55_w8.py","preflight_w55_w8.py"):
        sources["src/scripts/"+n]=file_hash(R/"src/scripts"/n)
    sources["src/tests/test_w55_w8.py"]=file_hash(R/"src/tests/test_w55_w8.py")
    for rel,digest in sources.items():
        p=module.OUT/"source_snapshot"/rel;p.parent.mkdir(parents=True,exist_ok=True)
        if p.exists():assert file_hash(p)==digest
        else:shutil.copy2(R/rel,p)
    p=module.OUT/"source_hashes.json"
    if p.exists():assert json.loads(p.read_text())==sources
    else:atomic_json(p,sources)
def main():
    p=argparse.ArgumentParser();p.add_argument("stage",choices=["prepare","launch","task"])
    p.add_argument("--seeds",nargs="+",type=int,default=[42,43]);p.add_argument("--index",type=int)
    x=p.parse_args();path=OUT/"jobs.json"
    if x.stage=="task":
        jobs=json.loads(path.read_text());task=jobs["tasks"][str(x.index)]
        module=MODULES[task["method"]];module.SEED=task["seed"]
        module.smoke(task["fold"]);module.train(task["fold"]);module.evaluate(task["fold"]);return
    assert x.seeds in ([42],[42,43])
    if path.exists():
        jobs=json.loads(path.read_text());assert jobs["seeds"]==x.seeds
    else:
        assert x.stage=="prepare";OUT.mkdir(parents=True,exist_ok=True)
        jobs=dict(seeds=x.seeds,setup={},tasks={},formal_runs=8*len(x.seeds))
        atomic_json(path,jobs)
    if x.stage=="prepare":
        for name,module in MODULES.items():
            snapshot(module);jobs["setup"].setdefault(name,{})
            for fold in a.FOLDS:
                if fold not in jobs["setup"][name]:
                    jobs["setup"][name][fold]=submit(name+"_setup_"+fold,"-m "+module.__name__+" setup --fold "+fold)
                    atomic_json(path,jobs)
        if "preflight" not in jobs:
            deps=":".join(j for group in jobs["setup"].values() for j in group.values())
            jobs["preflight"]=submit("W558_preflight",str(R/"src/scripts/preflight_w55_w8.py"),deps,True)
            atomic_json(path,jobs)
    else:
        assert json.loads((OUT/"preflight.json").read_text())["status"]=="passed"
        for module in MODULES.values():
            snapshot(module)
            for fold in a.FOLDS:module.verify(fold,True)
        if "array" in jobs:raise RuntimeError("Already submitted; no duplicate run")
        tasks=[dict(method=n,fold=f,seed=s) for s in x.seeds for n in MODULES for f in a.FOLDS]
        jobs["tasks"]={str(i):t for i,t in enumerate(tasks)}
        atomic_json(path,jobs)
        jobs["array"]=submit("W558_train",str(Path(__file__).resolve())+" task --index "+'$SLURM_ARRAY_TASK_ID',
            jobs["preflight"],True,"0-"+str(len(tasks)-1)+"%2");atomic_json(path,jobs)
        jobs["aggregate"]=submit("W558_report",str(R/"src/scripts/aggregate_w55_w8.py"),jobs["array"])
        atomic_json(path,jobs)
    print(json.dumps(jobs),flush=True)
if __name__=="__main__":main()
