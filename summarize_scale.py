"""Recompute the wider-model comparison using only the Python standard library."""

import csv
import json
import sys
from itertools import pairwise
from pathlib import Path
from statistics import mean

from scale import BLOCKS, CAP, CASES, EVAL, GOALS, STEPS

ROOT = Path("results/scale")


def read_csv(path):
    with path.open() as fp:
        return list(csv.DictReader(fp))


def memory(samples, start, stop):
    """Nearest-sample estimate within a window, with half gaps at the edges."""
    pts = [(stamp, value) for stamp, value in samples if start <= stamp <= stop]
    assert len(pts) >= 2
    boundaries = [start] + [(x[0] + y[0]) / 2 for x, y in pairwise(pts)] + [stop]
    area = sum(
        (b - a) * v for (a, b), (_, v) in zip(pairwise(boundaries), pts, strict=True)
    )
    return {
        "avg_pss": area / (stop - start),
        "mib_s": area,
        "peak_pss": max(v for _, v in pts),
    }


def validate(rows, case, seed, elapsed):
    _, width, mode = CASES[case]
    h = width if mode == "full" else width // 4
    tr = ev = 0
    hist = []
    assert len(rows) >= STEPS
    for i, r in enumerate(rows, 1):
        assert r["seed"] == seed and r["mode"] == mode and r["check"] == i
        if h < width and len(hist) >= 3 and hist[-1] >= 0.95 * hist[-3]:
            ev += 2 * 256 * (h * (h + 65) + 2 * h * (2 * h + 65))
            h *= 2
            hist = []
        assert r["width"] == h and r["chars"] == i * BLOCKS * 32
        tr += 6 * BLOCKS * 32 * h * (h + 65)
        ev += 2 * EVAL * 32 * h * (h + 65)
        assert r["train_GFLOP"] == tr / 1e9 and r["eval_GFLOP"] == ev / 1e9
        assert 0 < r["seconds"] < r["stamp"] <= elapsed
        assert r["val_BPC"] > 0 and (r["test_BPC"] is not None) == (i == len(rows))
        hist.append(r["val_BPC"])
    for a, b in pairwise(rows):
        assert a["seconds"] < b["seconds"] and a["stamp"] < b["stamp"]
        assert 0 < a["peak_rss_kib"] <= b["peak_rss_kib"]
    assert tr + ev <= CAP and h == width
    if case in ("wide", "grow", "next"):
        assert tr + ev + (6 * BLOCKS + 2 * EVAL) * 32 * h * (h + 65) > CAP
    if mode == "full":
        assert len(rows) == STEPS


def load(root=ROOT):
    env = json.loads((root / "environment.json").read_text())
    assert env["cap"] == CAP and tuple(env["goals"]) == GOALS
    entries = read_csv(root / "times.csv")
    sessions = {}
    for entry in entries:
        tag = entry["tag"]
        elapsed = float(entry["elapsed_s"])
        case, seeds = tag.split("-")
        samples = []
        for record in read_csv(root / f"{tag}-memory.csv"):
            samples.append(
                (
                    float(record["stamp"]),
                    sum(int(record[f"pss_kib_{i}"]) for i in seeds) / 1024,
                )
            )
        assert all(a[0] < b[0] for a, b in pairwise(samples))
        runs = []
        for seed in seeds:
            rows = [
                {
                    k: (v if k == "mode" else float(v) if v else None)
                    for k, v in rec.items()
                }
                for rec in read_csv(root / f"{tag}-{seed}.csv")
            ]
            validate(rows, case, int(seed), elapsed)
            runs.append(rows)
        start = max(r[0]["stamp"] - r[0]["seconds"] for r in runs)
        stop = min(r[-1]["stamp"] for r in runs)
        session = {
            "runs": runs,
            "elapsed": elapsed,
            "samples": samples,
            "start": start,
            "stop": stop,
        }
        assert tag not in sessions
        sessions[tag] = session
    assert set(sessions) == {f"{k}-{s}" for k in CASES for s in range(3)} | {
        "wide-01",
        "grow-01",
    }
    for case in ("wide", "grow"):
        for seed, concurrent in enumerate(sessions[case + "-01"]["runs"]):
            single = sessions[f"{case}-{seed}"]["runs"][0]
            for a, b in zip(single, concurrent, strict=True):
                for key in [
                    "val_BPC",
                    "test_BPC",
                    "width",
                    "chars",
                    "train_GFLOP",
                    "eval_GFLOP",
                ]:
                    assert a[key] == b[key]
    return sessions


def metrics(session, check=-1):
    rows = session["runs"][0]
    row = rows[check]
    return dict(
        chars=row["chars"],
        gflop=row["train_GFLOP"] + row["eval_GFLOP"],
        val=row["val_BPC"],
        seconds=row["seconds"],
        peak_rss=row["peak_rss_kib"] / 1024,
        **memory(session["samples"], session["start"], row["stamp"]),
    )


def avg(records):
    return {key: mean(r[key] for r in records) for key in records[0]}


def summarize(data):
    summary = {}
    for case in CASES:
        ss = [data[f"{case}-{i}"] for i in range(3)]
        rows = [s["runs"][0] for s in ss]
        stats = {
            key: avg([metrics(s, k) for s in ss])
            for key, k in [("early", 2), ("matched", STEPS - 1), ("last", -1)]
        }
        stats["test"] = [r[-1]["test_BPC"] for r in rows]
        stats["baseline"] = rows[0][-1]["unigram_test"]
        for goal in GOALS:
            hits = [
                next((x for x in run if x["val_BPC"] <= goal), None) for run in rows
            ]
            stats[goal] = [x["seconds"] if x else None for x in hits]
        summary[case] = stats
    return summary


def pairs(data, case):
    ss = [data[f"{case}-{i}"] for i in (0, 1)]
    together = data[case + "-01"]
    return dict(
        serial=sum(x["elapsed"] for x in ss),
        parallel=together["elapsed"],
        solo_peak=max(metrics(x)["peak_pss"] for x in ss),
        **memory(together["samples"], together["start"], together["stop"]),
    )


def report(data):
    for case, stats in summarize(data).items():
        print(case, "unigram test", round(stats["baseline"], 4))
        for key in ("early", "matched", "last"):
            print(key, " ".join(f"{k}={v:.4f}" for k, v in stats[key].items()))
        print("test", stats["test"], "mean", round(mean(stats["test"]), 4))
        for goal in GOALS:
            sec = stats[goal]
            print(
                goal,
                sec,
                "mean",
                round(mean(sec), 4) if all(sec) else "not reached on all seeds",
            )
        if case in ("wide", "grow"):
            print("pair", pairs(data, case))


if __name__ == "__main__":
    report(load(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT))
