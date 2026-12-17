"""Strictly finish all scene shards before locking the paired experiment."""
import json
from pathlib import Path
import subprocess
import sys
from cvgte.training import prepare_comparison, atomic_json
root=Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project')
data=root/'outputs/mvgt_preprocessed_full_v2'
out=root/'outputs/compare_full_v2'
subprocess.run([sys.executable,str(root/'src/scripts/prepare_mvgt_merge.py'),'--root',str(data)],check=True)
config=json.loads((root/'src/configs/mvgt_train_v2.json').read_text())
summary=prepare_comparison(config,data/'manifest.jsonl',data/'labels2d.jsonl',out)
print(json.dumps(summary,indent=2),flush=True)
