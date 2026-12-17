# 从 hf-mirror.com 下载视觉编码器权重（只取视觉相关文件），记录 revision 与 sha256。登录节点执行。
import hashlib, json, os, sys
from pathlib import Path
os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')
from huggingface_hub import snapshot_download, HfApi
ROOT = Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project/models')
REPOS = {'siglip2-so400m-patch16-512': 'google/siglip2-so400m-patch16-512', 'clip-vit-large-patch14-336': 'openai/clip-vit-large-patch14-336'}
record = {}
for name, repo in REPOS.items():
    info = HfApi(endpoint=os.environ['HF_ENDPOINT']).model_info(repo)
    path = snapshot_download(repo, revision=info.sha, local_dir=ROOT / name, endpoint=os.environ['HF_ENDPOINT'],
                             allow_patterns=['*.json', '*.safetensors', '*.txt', '*.model'] + (['pytorch_model.bin'] if 'clip' in name else []))
    files = {}
    for f in sorted(Path(path).rglob('*')):
        if f.is_file() and '.cache' not in f.parts:
            h = hashlib.sha256(); h.update(f.read_bytes()); files[str(f.relative_to(path))] = dict(bytes=f.stat().st_size, sha256=h.hexdigest())
    record[name] = dict(repo=repo, revision=info.sha, endpoint=os.environ['HF_ENDPOINT'], path=str(path), files=files)
    print(name, info.sha, sum(v['bytes'] for v in files.values()), flush=True)
(ROOT / 'encoders_manifest.json').write_text(json.dumps(record, indent=1))
