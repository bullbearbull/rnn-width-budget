"""Audit decisions, recompute costs and aggregate paired results. Standard library only."""

import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path
from statistics import mean, median


def cost(n, chunk):
    # Forward, temporal gradients, parameter gradients, plus one validation pass.
    unit = 2 * (31 * n * n + 32 * n * 65)
    return unit * (3 * chunk * 16 + 128)


def check(rows, meta, mode, seed):
    assert len(rows) == meta["blocks"]
    n = {"fixed128": 128, "fixed32": 32}.get(mode, 32)
    history = []
    peak = 0
    for j, r in enumerate(rows):
        assert int(r["steps"]) == (j + 1) * meta["chunk"] and int(r["seed"]) == seed
        assert mode == r["mode"] and int(r["start_width"]) == n
        assert int(r["peak_kib"]) >= peak
        peak = int(r["peak_kib"])
        trigger = (
            mode in ("plateau", "trial")
            and n < 512
            and len(history) >= 2
            and history[-2] - history[-1] < meta["min_gain"]
        )
        assert bool(int(r["trigger"])) == trigger
        width = int(r["width"])
        assert math.isfinite(float(r["val_bpc"]))
        ops = cost(width, meta["chunk"])
        assert ops == int(r["winner_ops"])
        if mode == "trial" and trigger:
            candidate = {32: 128, 128: 256, 256: 512}[n]
            other = int(r["other_width"])
            assert {width, other} == {n, candidate}
            scores = {width: float(r["val_bpc"]), other: float(r["other_val_bpc"])}
            assert (scores[n] - scores[candidate] >= meta["accept"]) == (
                width == candidate
            )
            ops += cost(other, meta["chunk"])
        else:
            assert not r["other_width"] and not r["other_val_bpc"]
            expected = n
            if mode == "schedule":
                expected = [32, 128, 256, 256][j // 3]
            elif trigger:
                expected = {32: 128, 128: 256, 256: 512}[n]
            assert width == expected
        assert ops == int(r["total_ops"])
        assert (
            sum(
                float(r[k])
                for k in (
                    "winner_train_s",
                    "winner_val_s",
                    "other_train_s",
                    "other_val_s",
                )
            )
            <= float(r["total_s"]) + 1e-9
        )
        assert bool(r["test_bpc"]) == (j == len(rows) - 1)
        if n != width:
            history = []
        history.append(float(r["val_bpc"]))
        n = width
    assert math.isfinite(float(rows[-1]["test_bpc"]))


def read(folder):
    meta = json.loads((folder / "environment.json").read_text())
    out = {}
    for mode in meta["modes"]:
        out[mode] = []
        for seed in range(meta["seeds"]):
            with (folder / f"{mode}-{seed}.csv").open() as f:
                rows = list(csv.DictReader(f))
            check(rows, meta, mode, seed)
            out[mode].append(rows)
    return out


def metrics(rows):
    def total(k):
        return sum(float(r[k]) for r in rows)

    time = total("total_s")
    ops = total("total_ops") / 1e9
    return {
        "seconds": time,
        "gflop": ops,
        "peak": int(rows[-1]["peak_kib"]) / 1024,
        "bpc": float(rows[-1]["test_bpc"]),
        "train": total("winner_train_s"),
        "val": total("winner_val_s"),
        "extra_time": time - total("winner_train_s") - total("winner_val_s"),
        "extra_gflop": ops - total("winner_ops") / 1e9,
        "trials": sum(bool(r["other_width"]) for r in rows),
        "accepts": sum(
            bool(r["other_width"]) and r["start_width"] != r["width"] for r in rows
        ),
        "width": int(rows[-1]["width"]),
    }


def avg(runs):
    values = [metrics(rows) for rows in runs]
    return {k: mean(m[k] for m in values) for k in values[0]}


def compare(data):
    for mode, runs in data.items():
        a = avg(runs)
        print(
            f"{mode:10} {a['gflop']:7.2f} GFLOP {a['seconds']:6.3f} s {a['peak']:6.2f} MiB {a['bpc']:.5f} BPC  widths {dict(Counter(metrics(r)['width'] for r in runs))}"
        )
    if "trial" not in data:
        return
    runs = data["trial"]
    a = avg(runs)
    print(
        f"Accepted {int(a['accepts'] * len(runs))} of {int(a['trials'] * len(runs))} trials. Discarded work + decision overhead: {a['extra_time']:.3f} s, {a['extra_gflop']:.2f} GFLOP per seed"
    )
    for mode, others in data.items():
        if mode == "trial":
            continue
        d = [
            metrics(r)["bpc"] - metrics(s)["bpc"]
            for r, s in zip(runs, others, strict=True)
        ]
        print(
            f"trial minus {mode:10} mean {mean(d):+.5f} median {median(d):+.5f} lower {sum(x < -1e-7 for x in d)}, tied within 1e-7 {sum(abs(x) <= 1e-7 for x in d)}, higher {sum(x > 1e-7 for x in d)}"
        )
    for seed, r in enumerate(runs):
        print(
            f"{seed}  {metrics(r)['bpc']:.5f}  ",
            " ".join(f"{row['width']}{'*' if row['other_width'] else ''}" for row in r),
        )


def suites(main="runs", small="small", extended="long"):
    first = read(Path(main)) | read(Path(small))
    second = read(Path(extended))
    # Extending the horizon must not affect earlier decisions or losses.
    for mode in second:
        for short, long in zip(first[mode], second[mode], strict=True):
            for a, b in zip(short, long[: len(short)], strict=True):
                for k in ("width", "val_bpc", "other_val_bpc", "total_ops"):
                    assert a[k] == b[k]
    return first, second


if __name__ == "__main__":
    for data in suites(*sys.argv[1:]):
        compare(data)
