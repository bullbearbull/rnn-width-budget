"""Reproduce short and budget runs, with rotated execution order."""

import argparse
import csv
from pathlib import Path

from threadpoolctl import threadpool_limits

from lm import V, run, train, val

HEADER = [
    "mode",
    "seed",
    "check",
    "width",
    "chars",
    "train_GFLOP",
    "eval_GFLOP",
    "seconds",
    "val_BPC",
    "test_BPC",
]
CAP = (6 * 2 * train[0].size + 2 * 16 * val[0].size) * 128 * (128 + V)


def collect(path, seeds, modes, capped):
    with path.open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(HEADER)
        for seed in seeds:
            first = seed % len(modes)
            for mode in modes[first:] + modes[:first]:
                rows = run(
                    seed,
                    mode,
                    checks=160 if capped else 16,
                    cap=CAP if capped else None,
                )
                writer.writerows(rows)
                f.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--extra",
        action="store_true",
        help="Only run new seeds 3 to 5 at the matrix FLOP cap",
    )
    parser.add_argument("--out", type=Path, default=Path("runs"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    modes = ["full", "adaptive", "scheduled"]
    with threadpool_limits(1):
        if args.extra:
            collect(args.out / "extra.csv", range(3, 6), modes, True)
        else:
            collect(args.out / "lm.csv", range(3), modes, False)
            collect(args.out / "budget.csv", range(3), ["adaptive"], True)
            collect(args.out / "scheduled.csv", range(3), ["scheduled"], True)
