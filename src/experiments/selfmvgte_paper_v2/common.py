import hashlib
import json
from pathlib import Path

ROOT = Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project')
OUT = ROOT/'outputs/selfmvgte_paper_v2'
SPLIT = ROOT/'outputs/mvgt_mixed_split_v1/mixed'
SEEDS = [42, 43]
NODES = ['gpu01', 'gpu03']
VARIANTS = {
    'P01': {'teacher': 'original', 'supervision': 'pseudo'},
    'P02': {'teacher': 'original', 'supervision': 'gt3d'},
    'P03': {'teacher': 'gat_token', 'supervision': 'pseudo'},
    'P04': {'teacher': 'gat_token', 'supervision': 'gt3d'},
}
SPLIT_HASH = '7fd5705876fe361f121b247990bf8d5d2f34e0cf862767349f154d135b245986'

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
    return h.hexdigest()

def atomic(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False));tmp.replace(path)

def rows():
    path=SPLIT/'manifest.jsonl'
    assert digest(path)==SPLIT_HASH
    return [json.loads(x) for x in path.read_text().splitlines()]

def cache_path(row):
    # Reuse the immutable DA3 maps; v2 changes only the finite search bound.
    return ROOT/'outputs/selfmvgte_paper_v1/geometry'/(row['sample_id'].replace('/','__')+'.npz')
