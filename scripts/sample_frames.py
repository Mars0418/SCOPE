"""Select evenly spaced prepared frames locally without copying the dataset."""

import argparse
from pathlib import Path

import numpy as np

from scope.demo import gallery
from scope.weights import INDEX


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--key", choices=INDEX, required=True)
    p.add_argument("--count", type=int, default=4)
    p.add_argument("--weights", default="checkpoints")
    p.add_argument("--output", required=True)
    a = p.parse_args()
    paths = sorted(a.folder.glob("*.npz"))
    if not paths or a.count <= 0:
        p.error("Expected prepared files and a positive count")
    chosen = [paths[i] for i in np.linspace(0, len(paths) - 1, min(a.count, len(paths)), dtype=int)]
    print(*(p.name for p in chosen), sep="\n")
    gallery(a.key, chosen, a.weights, a.count).savefig(a.output, dpi=150)


if __name__ == "__main__":
    main()
