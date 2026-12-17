"""GPU checks only; models are discarded, no formal optimization checkpoint."""
import json
from pathlib import Path
from cvgte import w55_p95_ablation as a,w8_w1_person_view as b
from cvgte.training import atomic_json
def main():
    results={}
    for name,module in (("W55",a),("W8",b)):
        module.SEED=42
        for fold in ("Commons","Kitchen"):
            module.smoke(fold)
            results[name+":"+fold]=json.loads((module.run_dir(fold)/"smoke.json").read_text())
    atomic_json(a.ROOT/"outputs/W55_W8_followup_v1/preflight.json",dict(status="passed",checks=results,formal_checkpoints_updated=False))
if __name__=="__main__":main()
