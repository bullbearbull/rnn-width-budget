"""Recompute paired summaries and verify the saved selection logs. Standard library."""

import csv
import json
import math
import statistics as st
import sys
from pathlib import Path


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def read_run(folder, mode, seed):
    data = rows(folder / f"{mode}-{seed}.csv")
    split = mode in ("random", "high", "low")
    if mode == "base":
        plan = [(180, 32), (360, 128), (540, 256)]
    else:
        plan = [(630, 288), (720, 320)] if split else [(630, 256), (720, 256)]
    for i, (r, (end, n)) in enumerate(zip(data, plan, strict=True)):
        assert (int(r["seed"]), r["mode"], int(r["steps"]), int(r["width"])) == (
            seed,
            mode,
            end,
            n,
        )
        assert math.isfinite(float(r["val_bpc"]))
        assert bool(r["test_bpc"]) == (end == 720)
        assert 0 <= float(r["selection_seconds"]) <= float(r["step_seconds"])
        # Independent matmul count for 16 sequences, 32 tokens, 65 logits.
        train_ops = (180 if mode == "base" else 90) * 6 * (496 * n * n + 512 * n * 65)
        probe_ops = 0
        if mode in ("high", "low"):
            m = n - 32
            k = 512 - m
            probe_ops = 4 * (
                4 * (496 * m * m + 512 * m * 65) + 2 * k * (512 * 65 + 2 * 496 * m)
            )
        assert abs(float(r["selection_gflop"]) * 1e9 - probe_ops) < 0.01
        assert abs(float(r["gflop"]) * 1e9 - probe_ops - train_ops) < 0.01
    return data


def selections(folder, mode, seed):
    events = json.loads((folder / f"{mode}-{seed}.json").read_text())
    pool = set(range(256))
    assert len(events) == 2
    for i, e in enumerate(events):
        assert e["after_step"] == 540 + i * 90 and e["eligible"] == sorted(pool)
        chosen = set(e["chosen"])
        assert len(chosen) == len(e["chosen"]) == 32 and chosen <= pool
        if mode != "random":
            order = sorted(zip(e["scores"], e["eligible"], strict=True))
            target = order[-32:] if mode == "high" else order[:32]
            assert chosen == {p for _, p in target}
        pool -= chosen
    assert len(pool) == 192
    return events


def collect(folder):
    meta = json.loads((folder / "environment.json").read_text())
    data = {mode: [] for mode in meta["modes"]}
    for i in range(meta["seeds"]):
        base = read_run(folder, "base", i)
        assert (
            selections(folder, "high", i)[0]["scores"]
            == selections(folder, "low", i)[0]["scores"]
        )
        selections(folder, "random", i)
        for m, records in data.items():
            run = base + read_run(folder, m, i)
            scores = {
                k: sum(float(r[k]) for r in run)
                for k in (
                    "step_seconds",
                    "selection_seconds",
                    "gflop",
                    "selection_gflop",
                )
            }
            scores["peak_mib"] = max(float(r["peak_kib"]) for r in run) / 1024
            scores["test_bpc"] = float(run[-1]["test_bpc"])
            assert math.isfinite(scores["test_bpc"])
            records.append(scores)
    return data


def means(data):
    return {
        m: {k: st.mean(r[k] for r in rows) for k in rows[0]} for m, rows in data.items()
    }


def diff(data, a, b):
    return [
        r["test_bpc"] - s["test_bpc"] for r, s in zip(data[a], data[b], strict=True)
    ]


def report(folder):
    data = collect(folder)
    print("mode    GFLOP   train s   select s  peak MiB  test BPC")
    for m, r in means(data).items():
        print(
            f"{m:7} {r['gflop']:7.2f} {r['step_seconds']:8.3f} {r['selection_seconds']:9.3f} {r['peak_mib']:9.2f} {r['test_bpc']:10.5f}"
        )
    print("seed", *data)
    for i, group in enumerate(zip(*data.values(), strict=True)):
        print(i, *[f"{r['test_bpc']:.5f}" for r in group])
    for a, b in (
        ("high", "random"),
        ("high", "low"),
        ("high", "hold"),
        ("high", "reset"),
        ("reset", "hold"),
        ("random", "hold"),
    ):
        d = diff(data, a, b)
        print(
            f"{a} - {b}  mean {st.mean(d):+.5f}, median {st.median(d):+.5f}, range [{min(d):+.5f}, {max(d):+.5f}], lower {sum(x < 0 for x in d)}/{len(d)}"
        )
    if (folder / "stability.csv").exists():
        audit = rows(folder / "stability.csv")
        for change in ("new_noise", "other_batches"):
            group = [r for r in audit if r["change"] == change]
            assert sorted(int(r["seed"]) for r in group) == list(
                range(len(data["hold"]))
            )
            print(
                change,
                "overlap",
                st.mean(int(r["overlap_of_32"]) for r in group),
                "mean rank correlation",
                round(st.mean(float(r["spearman"]) for r in group), 4),
            )


if __name__ == "__main__":
    report(Path(sys.argv[1] if len(sys.argv) > 1 else "runs"))
