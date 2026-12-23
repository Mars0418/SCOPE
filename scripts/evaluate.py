"""Score a SCOPE checkpoint on prepared frames. Use --paper for benchmark metrics."""

import json
from pathlib import Path

from scope.runner import evaluate, parse_run, parser


def main():
    p = parser(__doc__)
    p.add_argument("--frames", required=True, type=Path)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--paper", action="store_true")
    a = parse_run(p)
    print(json.dumps(evaluate(a), allow_nan=False))


if __name__ == "__main__":
    main()
