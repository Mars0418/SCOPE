"""Download SCOPE checkpoints by dataset, fold and seed, or verify local copies."""

import argparse

from scope.weights import INDEX, fetch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--dataset", choices=["mvgt", "egobody", "gfie", "egobody-to-mvgt", "all"], required=True
    )
    p.add_argument("--fold", type=str.lower)
    p.add_argument("--seed", type=int, choices=[42, 43])
    p.add_argument("--output", default="checkpoints")
    a = p.parse_args()
    keys = [
        k
        for k, v in INDEX.items()
        if a.dataset in ("all", v["dataset"])
        and a.fold in (None, v["fold"].lower())
        and a.seed in (None, v["seed"])
    ]
    if not keys:
        p.error("No checkpoint matches that dataset and fold")
    for key in keys:
        print(fetch(key, a.output))


if __name__ == "__main__":
    main()
