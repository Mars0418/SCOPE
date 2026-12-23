"""Resolve local sample, recording and wearer lists from the EgoBody-10 builder."""

import argparse
import json
from pathlib import Path


def index(folder):
    assignments, wearers, samples = {}, {}, {}
    for split, count, n in [("train", 76117, 59), ("val", 17058, 19), ("test", 31582, 26)]:
        ids, people = [], set()
        for file in sorted((folder / split).glob("*.jsonl")):
            name = file.stem
            if name in assignments:
                raise ValueError(f"Repeated recording {name}")
            assignments[name] = split
            people.add(name.split("_")[2])
            with file.open() as stream:
                for row in map(json.loads, stream):
                    if row["recording"] != name or row["split"] != split:
                        raise ValueError(f"Invalid assignment in {file}")
                    ids.append(row["sample_id"])
        if (
            len(ids) != count
            or len(set(ids)) != count
            or list(assignments.values()).count(split) != n
        ):
            raise ValueError(f"Incomplete or duplicate samples in {split}")
        wearers[split] = sorted(people)
        samples[split] = ids
    if set(wearers["test"]).intersection(wearers["train"] + wearers["val"]):
        raise ValueError("Test wearer leakage")
    return dict(
        protocol="egobody-wearer-holdout-10room-v1",
        recordings=assignments,
        wearers=wearers,
        sample_ids=samples,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("builder", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(index(args.builder), indent=2))
