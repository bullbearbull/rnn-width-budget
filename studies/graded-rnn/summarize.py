"""Read archived CSVs with just the Python standard library."""

import csv
import json
import math
import sys
from pathlib import Path
from statistics import mean


def read(path):
    with path.open() as fp:
        return list(csv.DictReader(fp))


def summarize(folder):
    meta = json.loads((folder / "environment.json").read_text())
    steps = meta["steps"]
    print(f"\n{folder}   {steps * 512:,} targets per seed")
    print("mode                params   GFLOP  seconds  MiB   BPC     seeds 0, 1, 2")
    for mode in meta["modes"]:
        results = []
        exits = []
        for seed in range(3):
            path = folder / f"{mode}-{seed}.csv"
            rows = read(path)
            assert len(rows) == 10
            prev = (0, 0, 0)
            for j, row in enumerate(rows, 1):
                assert row["mode"] == mode and int(row["seed"]) == seed
                assert int(row["stage"]) == j and int(row["steps"]) == j * steps // 10
                assert math.isfinite(float(row["val_bpc"]))
                now = tuple(
                    float(row[key]) for key in ("train_gflop", "seconds", "peak_kib")
                )
                assert now[0] > prev[0] and now[1] > prev[1] and now[2] >= prev[2]
                prev = now
                assert bool(row["test_bpc"]) == (j == 10)
            row = rows[-1]
            assert math.isfinite(float(row["test_bpc"]))
            if mode in ("prefix", "window", "zero", "zero_independent"):
                assert sum(int(r["active"]) for r in rows) == 327491
                assert all(
                    0.099 < float(r["active"]) / int(r["total"]) < 0.102 for r in rows
                )
            results.append(row)
            if mode.startswith("zero"):
                e = read(path.with_suffix(".exits"))
                assert [int(r["depth"]) for r in e] == [1, 2, 3]
                assert row["test_bpc"] == e[-1]["test_bpc"]
                exits.append(e)

        def avg(key, results=results):
            return mean(float(row[key]) for row in results)

        seeds = " ".join(f"{float(row['test_bpc']):.4f}" for row in results)
        print(
            f"{mode:19} {avg('total'):6.0f} {avg('train_gflop'):7.2f} {avg('seconds'):7.2f} {avg('peak_kib') / 1024:6.2f} {avg('test_bpc'):.4f}   {seeds}"
        )
        if exits:
            for depth, group in enumerate(zip(*exits, strict=True), 1):
                print(
                    f"  exit {depth}   {avg('test_bpc', group):.4f} BPC, {avg('forward_gflop', group):.2f} GFLOP"
                )


if __name__ == "__main__":
    for path in sys.argv[1:] or ["runs", "extra", "budget", "independent"]:
        summarize(Path(path))
