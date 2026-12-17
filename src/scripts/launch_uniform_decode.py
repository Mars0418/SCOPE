"""Submit resumable GT-only uniform ablations; no pseudo or mixed training."""
import json,subprocess
from cvgte.uniform_experiment import ROOT,OUT,setup
from cvgte.training import atomic_json
setup()
ledger=OUT/"jobs.json"
if ledger.exists():
    print(ledger.read_text());raise SystemExit("Already submitted; inspect existing jobs")
report={"status":"submitted","GT2D_only":True,"jobs":{}}
def submit(name,args,dependencies=()):
    command=["sbatch","--parsable","--job-name="+name,"--output="+str(OUT/(name+"-%j.log"))]
    if dependencies:command+=["--dependency=afterok:"+":".join(dependencies)]
    command+=[str(ROOT/"src/scripts/v2.sbatch")]+args
    job=subprocess.check_output(command,text=True).strip().split(";")[0]
    report["jobs"][name]=job;atomic_json(ledger,report);print(name,job,flush=True)
    return job
radius=submit("uni_radius",["-m","cvgte.uniform_experiment","radius"])
a0=submit("uni_A0_eval",["-m","cvgte.uniform_experiment","evaluate","--arm","A0"],[radius])
a1=submit("uni_A1_train",["-m","cvgte.uniform_experiment","train","--arm","A1"])
preps=[submit("uni_eye_"+s,["-m","cvgte.uniform_experiment","prepare","--scene",s])
    for s in ["Commons","Kitchen","Lab","Shop"]]
merge=submit("uni_eye_merge",["-m","cvgte.uniform_experiment","merge"],preps)
audit=submit("uni_eye_audit",["-m","cvgte.uniform_experiment","eye_audit"],[merge])
a2=submit("uni_A2_train",["-m","cvgte.uniform_experiment","train","--arm","A2"],[merge])
e1=submit("uni_A1_eval",["-m","cvgte.uniform_experiment","evaluate","--arm","A1"],[a1,radius])
e2=submit("uni_A2_eval",["-m","cvgte.uniform_experiment","evaluate","--arm","A2"],[a2,radius])
early=submit("uni_heatmaps",["-m","cvgte.uniform_visualize"],[a0])
submit("uni_delivery",["-m","cvgte.uniform_visualize","--final"],[a0,e1,e2,audit,early])
print(json.dumps(report,indent=2))
