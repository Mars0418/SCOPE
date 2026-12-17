#!/usr/bin/env python
"""Index genuine release and build a resumable shared feature cache."""
import argparse
import json
from pathlib import Path
from cvgte.data import index_release
from cvgte.preprocess import canonical_labels, read_jsonl, process

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--limit-per-split', type=int)
    parser.add_argument('--index-only', action='store_true')
    parser.add_argument('--limit-per-scene', type=int)
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    index = index_release(cfg['dataset_root'], out, cfg)
    print(json.dumps(index), flush=True)
    records = read_jsonl(out / 'inputs.jsonl')
    canonical_labels(records, read_jsonl(out / 'evaluation_only.jsonl'), out / 'labels2d.jsonl', cfg['image_size'][0])
    if not args.index_only:
        print(json.dumps(process(records, out, cfg['project_root'], cfg, args.limit_per_scene, args.limit_per_split)), flush=True)

if __name__ == '__main__':
    main()
