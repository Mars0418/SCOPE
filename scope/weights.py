"""Download and verify trained SCOPE models with GitHub CLI."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import torch
from .model import SCOPE

INDEX = json.loads(Path(__file__).with_name('weights.json').read_text())


def verify(path, item):
    if hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']:
        raise ValueError(f'Checksum mismatch for {path.name}')


def fetch(key, directory='checkpoints'):
    item = INDEX[key]
    path = Path(directory) / item['file']
    if path.exists():
        verify(path, item)
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        tmp = Path(folder) / path.name
        subprocess.run(['gh', 'release', 'download', 'scope-weights-v1', '--repo',
                        'Mars0418/SCOPE', '--pattern', path.name, '--dir', folder], check=True)
        verify(tmp, item)
        tmp.replace(path)
    return path


def load_model(checkpoint, device='cpu'):
    model = SCOPE()
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    model.load_state_dict(state.get('state_dict', state), strict=True)
    return model.to(device).eval()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=['mvgt', 'egobody', 'gfie', 'egobody-to-mvgt', 'all'], required=True)
    p.add_argument('--fold', type=str.lower)
    p.add_argument('--seed', type=int, choices=[42, 43])
    p.add_argument('--output', default='checkpoints')
    a = p.parse_args()
    keys = [k for k, v in INDEX.items() if a.dataset in ('all', v['dataset'])
            and a.fold in (None, v['fold'].lower()) and a.seed in (None, v['seed'])]
    if not keys:
        p.error('No checkpoint matches that dataset and fold')
    for key in keys:
        print(fetch(key, a.output))
