"""Audit the captured runs and aggregate paired comparisons using the standard library."""

import csv
import json
import math
import sys
from pathlib import Path
from statistics import mean


def records(folder, mode, seed):
    with (folder / f"{mode}-{seed}.csv").open() as fp:
        rows = list(csv.DictReader(fp))
    assert len(rows) == 4
    total = 0
    elapsed = peak = steps = 0
    for j, row in enumerate(rows, 1):
        assert (
            row["mode"] == mode and int(row["seed"]) == seed and int(row["stage"]) == j
        )
        n = int(row["width"])
        plan = {
            "wide": [512] * 4,
            "fixed256": [256] * 4,
            "hold256": [32, 128, 256, 256],
        }.get(mode, [32, 128, 256, 512])
        assert n == plan[j - 1]
        assert int(row["block"]) == ((256 if mode == "fixed256" else 512) // n) ** 2
        assert int(row["representatives"]) == n * n + 131 * n + 65
        m = int(row["computed_width"])
        assert m == (512 if mode == "dense_ties" else n)
        updates = int(row["steps"]) - steps
        windows = int(row["windows"])
        assert updates > 0 and updates % windows == 0
        # Two full products (forward/backward state) and one or a fraction
        # for the parameter gradient. Each window gets equal updates.
        cost = 2 * (31 * 16 * m * m + 32 * 16 * m * 65)
        total += cost * (2 * updates + updates // windows)
        assert abs(float(row["gflop"]) * 1e9 - total) < 0.01
        assert float(row["seconds"]) > elapsed and int(row["peak_kib"]) >= peak
        assert math.isfinite(float(row["val_bpc"]))
        assert bool(row["test_bpc"]) == (j == 4)
        steps = int(row["steps"])
        elapsed = float(row["seconds"])
        peak = int(row["peak_kib"])
    assert math.isfinite(float(rows[-1]["test_bpc"]))
    return rows


def collect(folder):
    modes = json.loads((folder / "environment.json").read_text())["modes"]
    data = {mode: [records(folder, mode, i) for i in range(3)] for mode in modes}
    for seed in range(3):
        for mode, j in (("last10", 3), ("half10", 2)):
            if mode in modes and "packed" in modes:
                for k in range(j):
                    assert (
                        data[mode][seed][k]["val_bpc"]
                        == data["packed"][seed][k]["val_bpc"]
                    )
    return data


def avg(runs, key, i=-1):
    return mean(float(run[i][key]) for run in runs)


def report(data):
    print(
        "mode           steps  GFLOP  train s  peak MiB   BPC    seed 0  seed 1  seed 2"
    )
    for mode, runs in data.items():
        seeds = "  ".join(f"{float(r[-1]['test_bpc']):.4f}" for r in runs)
        print(
            f"{mode:14} {avg(runs, 'steps'):4.0f}  {avg(runs, 'gflop'):6.2f} {avg(runs, 'seconds'):6.2f}    {avg(runs, 'peak_kib') / 1024:6.2f}    {avg(runs, 'test_bpc'):.4f}  {seeds}"
        )
    print("\nCumulative peak RSS (MiB) after each quarter")
    for mode, runs in data.items():
        print(
            f"{mode:14}",
            " ".join(f"{avg(runs, 'peak_kib', i) / 1024:.2f}" for i in range(4)),
        )
    if {"dense_ties", "packed"} <= data.keys():
        gap = max(
            abs(float(a[-1]["test_bpc"]) - float(b[-1]["test_bpc"]))
            for a, b in zip(data["dense_ties"], data["packed"], strict=True)
        )
        print(f"Max dense vs compact |test BPC difference| = {gap:.8g}")
    if "wide" in data:
        ref = data["wide"]
        print("\nChanges vs wide, based on ratios of means")
        for mode, runs in data.items():
            changes = [
                100 * (avg(runs, key) / avg(ref, key) - 1)
                for key in ("gflop", "seconds", "peak_kib")
            ]
            print(
                f"{mode:14} GFLOP {changes[0]:+.2f}%  time {changes[1]:+.2f}%  peak {changes[2]:+.2f}%  BPC {avg(runs, 'test_bpc') - avg(ref, 'test_bpc'):+.5f}"
            )


if __name__ == "__main__":
    all_modes = {}
    for folder in sys.argv[1:] or ["runs", "controls", "final-stage"]:
        all_modes.update(collect(Path(folder)))
    if "hold256" in all_modes and "last10_long" in all_modes:
        for seed in range(3):
            for j in range(3):
                assert (
                    all_modes["hold256"][seed][j]["val_bpc"]
                    == all_modes["last10_long"][seed][j]["val_bpc"]
                )
    if "full720" in all_modes and "last10_long" in all_modes:
        for seed in range(3):
            for j in range(3):
                assert (
                    all_modes["full720"][seed][j]["val_bpc"]
                    == all_modes["last10_long"][seed][j]["val_bpc"]
                )
    report(all_modes)
