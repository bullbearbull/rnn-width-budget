"""Validate the Linux benchmark against the replay logs and report paired costs."""

import csv
import sys
from itertools import pairwise
from pathlib import Path
from statistics import mean

from analyze import compare, load, read

ROOT = Path("results/benchmark")
CONDITIONS = ("full-serial", "adaptive-serial", "full-parallel", "adaptive-parallel")


def model_bytes(width):
    """FP32 parameters + two Adam moment arrays. Excludes all workspaces."""
    params = width**2 + 2 * 65 * width + width + 65
    return 3 * 4 * params


def inspect_runs(root=ROOT):
    replay = Path("results/replay")
    _, reference = load(replay)
    reference.update(read(replay / "extra.csv"))
    with (root / "pairs.csv").open() as f:
        pairs = list(csv.DictReader(f))
    assert len(pairs) == 12
    assert {(r["condition"], int(r["pair"])) for r in pairs} == {
        (name, i) for name in CONDITIONS for i in range(3)
    }
    groups = {}
    for name in CONDITIONS:
        mode, policy = name.split("-")
        rows = sorted(
            [r for r in pairs if r["condition"] == name], key=lambda r: int(r["pair"])
        )
        runs = []
        for s in range(6):
            actual = read(root / f"{name}-{s}.csv")
            key = mode, s
            compare({key: reference[key]}, actual)
            run = actual[key]
            assert all(
                0 < r["seconds"] <= r["stamp"] <= float(rows[s // 2]["elapsed_s"])
                for r in run
            )
            for prev, curr in pairwise(run):
                assert prev["stamp"] < curr["stamp"]
                assert 0 < prev["peak_rss_kib"] <= curr["peak_rss_kib"]
            runs.append(run)
        for idx, r in enumerate(rows):
            assert 0 < float(r["early_pss_kib"]) <= float(r["peak_pss_kib"])
            assert 0 < int(r["early_samples"]) <= int(r["samples"])
            a, b = runs[2 * idx : 2 * idx + 2]
            # Distinguish overlap of training from overlap of process startup.
            start_b = b[0]["stamp"] - b[0]["seconds"]
            assert (start_b < a[-1]["stamp"]) == (policy == "parallel")
        groups[name] = (rows, runs)
    return groups


def summary(groups):
    out = {}
    for name, (pairs, runs) in groups.items():

        def target(goal, field="seconds", runs=runs):
            return mean(
                next(r[field] for r in run if r["val_BPC"] <= goal) for run in runs
            )

        out[name] = {
            "early_rss": mean(run[5]["peak_rss_kib"] for run in runs) / 1024,
            "rss340": target(3.40, "peak_rss_kib") / 1024,
            "rss320": target(3.20, "peak_rss_kib") / 1024,
            "peak_rss": mean(run[-1]["peak_rss_kib"] for run in runs) / 1024,
            "early_pss": mean(float(r["early_pss_kib"]) for r in pairs) / 1024,
            "peak_pss": mean(float(r["peak_pss_kib"]) for r in pairs) / 1024,
            "bpc340": target(3.4),
            "bpc320": target(3.2),
            "two_passes": mean(run[15]["seconds"] for run in runs),
            "per_job": mean(run[-1]["seconds"] for run in runs),
            "pair_time": mean(float(r["elapsed_s"]) for r in pairs),
            "test_bpc": mean(run[-1]["test_BPC"] for run in runs),
        }
    return out


def report(groups):
    costs = summary(groups)
    print(
        "Parameters and Adam buffers (KiB):",
        {h: model_bytes(h) / 1024 for h in (32, 64, 128)},
    )
    print(
        "Memory in MiB, time in seconds. RSS is per process, PSS covers active workers."
    )
    for name, metrics in costs.items():
        print(name)
        print("  " + "  ".join(f"{k}={v:.4f}" for k, v in metrics.items()))
    for mode in ("full", "adaptive"):
        serial, parallel = [
            groups[f"{mode}-{policy}"][0] for policy in ("serial", "parallel")
        ]
        ratios = [
            float(b["elapsed_s"]) / float(a["elapsed_s"])
            for a, b in zip(serial, parallel)
        ]
        saved = 100 * (
            1
            - costs[f"{mode}-parallel"]["pair_time"]
            / costs[f"{mode}-serial"]["pair_time"]
        )
        print(f"{mode} pair time saved: {saved:.2f}% (ratio of means)")
        print("  savings by pair:", [round(100 * (1 - x), 2) for x in ratios])
    for left, right in (
        ("full-serial", "adaptive-serial"),
        ("full-parallel", "adaptive-parallel"),
    ):
        print(f"{right} vs {left} (% change)")
        print(
            {
                k: round(100 * (costs[right][k] / v - 1), 2)
                for k, v in costs[left].items()
            }
        )


if __name__ == "__main__":
    report(inspect_runs(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT))
