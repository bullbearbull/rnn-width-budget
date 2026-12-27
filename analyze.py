"""Check every interval and report ratios of means, with paired seeds."""

import csv
import sys
from collections import defaultdict
from math import isclose
from pathlib import Path
from statistics import mean

MODES = ("full", "scheduled", "adaptive")
TARGETS = (3.40, 3.20, 3.10, 3.0, 2.95, 2.90)
LIMIT = (6 * 1784576 + 2 * 16 * 111488) * 128 * 193


def read(path):
    runs = defaultdict(list)
    with path.open() as file:
        for row in csv.DictReader(file):
            key = row.pop("mode"), int(row.pop("seed"))
            v = {k: float(x) if x else None for k, x in row.items()}
            v["g"] = v["train_GFLOP"] + v["eval_GFLOP"]
            runs[key].append(v)
    for (mode, seed), rows in runs.items():
        rows.sort(key=lambda r: r["check"])
        h = 128 if mode == "full" else 32
        history = []
        chars = train = ev = elapsed = 0
        for i, r in enumerate(rows):
            if h < 128 and (
                (mode == "scheduled" and i in (5, 10))
                or (
                    mode == "adaptive"
                    and len(history) >= 3
                    and history[-1] >= 0.95 * history[-3]
                )
            ):
                ev += sum(2 * 256 * size * (size + 65) for size in (h, h * 2))
                h *= 2
                history = []
            block = 111552 if i % 8 < 4 else 111520
            chars += block
            train += 6 * block * h * (h + 65)
            ev += 2 * 111488 * h * (h + 65)
            history.append(r["val_BPC"])
            assert (r["check"], r["width"], r["chars"]) == (i + 1, h, chars), (
                mode,
                seed,
                i,
            )
            assert r["seconds"] > elapsed and r["val_BPC"] > 0
            elapsed = r["seconds"]
            assert r["train_GFLOP"] == train / 1e9 and r["eval_GFLOP"] == ev / 1e9
            assert (r["test_BPC"] is not None) == (i == len(rows) - 1)
        if path.stem != "lm" or mode == "full":
            next_size = 111552 if len(rows) % 8 < 4 else 111520
            assert (
                h == 128
                and train + ev
                <= LIMIT
                < train + ev + (6 * next_size + 2 * 111488) * 128 * 193
            )
        if path.stem == "lm":
            assert len(rows) == 16
    return dict(runs)


def compare(a, b, prefix=False):
    if not prefix:
        assert set(a) == set(b)
    for key, rows in b.items():
        ref = a[key]
        assert len(rows) >= len(ref) if prefix else len(rows) == len(ref)
        for left, right in zip(ref, rows):
            for k, v in left.items():
                if k == "seconds" or (prefix and k == "test_BPC"):
                    continue
                assert right[k] == v or (
                    v is not None
                    and right[k] is not None
                    and isclose(right[k], v, abs_tol=1e-6)
                ), (key, k, v, right[k])


def group(runs, mode):
    return [runs[k] for k in sorted(runs) if k[0] == mode]


def report(runs):
    for mode in MODES:
        rr = group(runs, mode)
        if not rr:
            continue
        last = [row[-1] for row in rr]
        print(
            mode,
            "n=",
            len(last),
            "mean chars/GFLOP/seconds/test_BPC",
            [
                round(mean(x[k] for x in last), 6)
                for k in ("chars", "g", "seconds", "test_BPC")
            ],
        )
        print("  test BPC by seed", [round(x["test_BPC"], 6) for x in last])
    for target in TARGETS:
        baseline = None
        for mode in MODES:
            rr = group(runs, mode)
            if not rr:
                continue
            hits = [
                next((r for r in rows if r["val_BPC"] <= target), None) for rows in rr
            ]
            if None in hits:
                print(target, mode, "not reached by every seed")
                continue
            costs = [mean(r[k] for r in hits) for k in ("g", "seconds")]
            if mode == "full":
                baseline = costs
            if baseline is not None:
                print(
                    target,
                    mode,
                    "GFLOP, seconds, % saved",
                    *[
                        round(v, 5)
                        for v in costs
                        + [100 * (1 - c / b) for c, b in zip(costs, baseline)]
                    ],
                )


def load(root):
    lm = read(root / "lm.csv")
    budget = read(root / "budget.csv")
    assert set(lm) == {(m, i) for m in MODES for i in range(3)}
    assert set(budget) == {("adaptive", i) for i in range(3)}
    compare(lm, budget, True)
    cap = {k: v for k, v in lm.items() if k[0] == "full"} | budget
    if (root / "scheduled.csv").exists():
        sched = read(root / "scheduled.csv")
        assert set(sched) == {("scheduled", i) for i in range(3)}
        compare(lm, sched, True)
        cap.update(sched)
    return lm, cap


if __name__ == "__main__":
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "results/replay")
    ref, ref_cap = load(Path("results/original"))
    lm, cap = load(root)
    compare(ref, lm)
    compare(ref_cap, {k: cap[k] for k in ref_cap})
    print("Original, same number of characters")
    report(ref)
    print("Original, FLOP cap")
    report(ref_cap)
    print("Replay, FLOP cap")
    report(cap)
    if (root / "extra.csv").exists():
        extra = read(root / "extra.csv")
        assert set(extra) == {(m, i) for m in MODES for i in range(3, 6)}
        print("Additional seeds, FLOP cap")
        report(extra)
        if len(cap) == 9:
            both = cap | extra
            print(
                "All six seeds under the same matrix FLOP cap (lower test BPC is better)"
            )
            for mode in MODES:
                final = [rows[-1] for rows in group(both, mode)]
                work = mean(row["g"] for row in final)
                score = mean(row["test_BPC"] for row in final)
                print(f"{mode:10} {work:6.2f} GFLOP   {score:.4f} test BPC")
            print("Paired test BPC differences vs full by seed")
            for mode in ("scheduled", "adaptive"):
                delta = [
                    both[mode, i][-1]["test_BPC"] - both["full", i][-1]["test_BPC"]
                    for i in range(6)
                ]
                print(mode, [round(v, 6) for v in delta], "mean", round(mean(delta), 6))
