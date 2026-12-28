"""Summarize the saved logs with Python's standard library."""

import csv
import itertools
from math import isfinite
from pathlib import Path
from statistics import mean


def group(folder, mode, steps):
    data = []
    for seed in range(3):
        with (Path(folder) / f"{mode}-{seed}.csv").open() as fp:
            rows = list(csv.DictReader(fp))
        assert len(rows) == 10
        for i, row in enumerate(rows, 1):
            assert int(row["steps"]) == i * steps // 10 and int(row["stage"]) == i
            assert int(row["seed"]) == seed and row["mode"] == mode
            assert int(row["total"]) == 361076
            ratio = int(row["trainable"]) / int(row["total"])
            if mode == "joint":
                assert ratio == 1
            else:
                assert 0.099 < ratio < 0.101
            assert (row["test_bpc"] != "") == (i == 10)
            assert float(row["val_bpc"]) > 0
        assert all(
            float(b["seconds"]) > float(a["seconds"])
            and int(b["peak_rss_kib"]) >= int(a["peak_rss_kib"])
            for a, b in itertools.pairwise(rows)
        )
        data.append(
            [
                float(rows[-1]["seconds"]),
                float(rows[-1]["peak_rss_kib"]) / 1024,
                float(rows[-1]["test_bpc"]),
            ]
        )
    assert all(isfinite(x) for point in data for x in point)
    return data


if __name__ == "__main__":
    print("mode steps  seconds peak_MiB test_BPC and per-seed test scores")
    for folder, mode, n in [
        ("runs", "joint", 200),
        ("runs", "window", 200),
        ("runs", "local", 200),
        ("longer", "window", 400),
        ("longer", "local", 800),
    ]:
        if not (Path(folder) / f"{mode}-2.csv").exists():
            continue
        values = group(folder, mode, n)
        avg = list(map(mean, zip(*values)))
        print(mode, n, *[round(t, 5) for t in avg], [round(v[2], 5) for v in values])
        if mode == "joint":
            baseline = avg
        else:
            print(
                "  change vs joint (% time, % peak, BPC difference):",
                *[round(100 * (a / b - 1), 2) for a, b in zip(avg[:2], baseline[:2])],
                round(avg[2] - baseline[2], 5),
            )
