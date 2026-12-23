"""Train one SCOPE scorer from prepared training and validation frames."""

from pathlib import Path

from scope.runner import parse_run, parser, train


def main():
    p = parser(__doc__)
    p.add_argument("--train", required=True, type=Path)
    p.add_argument("--val", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--seed", default=42, type=int)
    p.add_argument("--epochs", type=int)
    p.add_argument("--weights", default="checkpoints")
    a = parse_run(p)
    if a.train.resolve() == a.val.resolve() or a.epochs < 1:
        p.error("Use separate training and validation splits and positive epochs")
    train(a)


if __name__ == "__main__":
    main()
