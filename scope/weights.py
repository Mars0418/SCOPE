"""Download and verify trained SCOPE models with GitHub CLI."""

import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import torch

from .model import SCOPE

INDEX = json.loads(Path(__file__).with_name("weights.json").read_text())


def verify(path, item):
    if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
        raise ValueError(f"Checksum mismatch for {path.name}")


def fetch(key, directory="checkpoints"):
    """Return a verified local checkpoint, downloading it only if absent."""
    if key not in INDEX:
        raise ValueError(f"Unknown checkpoint: {key}. Available: {', '.join(INDEX)}")
    item = INDEX[key]
    path = Path(directory) / item["file"]
    if path.exists():
        verify(path, item)
        return path
    if not shutil.which("gh"):
        raise RuntimeError(f"Install GitHub CLI or put {path.name} in {path.parent}.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        tmp = Path(folder) / path.name
        subprocess.run(
            [
                "gh",
                "release",
                "download",
                "--repo",
                "Mars0418/SCOPE",
                "--pattern",
                path.name,
                "--dir",
                folder,
            ],
            check=True,
        )
        verify(tmp, item)
        tmp.replace(path)
    return path


def load_model(checkpoint, device="cpu"):
    model = SCOPE()
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state.get("state_dict", state), strict=True)
    return model.to(device).eval()


def load_pretrained(key, directory="checkpoints", device="cpu"):
    """Load a named, checksum-verified SCOPE scorer in evaluation mode."""
    return load_model(fetch(key, directory), device=device)
