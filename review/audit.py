"""Audit the CSVs and NPZ in an extracted kit with independent checks, no fitting."""

from collections import defaultdict
from csv import DictReader
from pathlib import Path
from statistics import mean, stdev
import sys
import numpy as np

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("kit")
d = np.load(root / "datasets/characters.npz", allow_pickle=False)
V = len(d["vocab"])
assert len(set(d["vocab"])) == V == 65
for split in ("train", "val", "test"):
    x, y = (d[p + "_" + split].ravel() for p in "xy")
    assert (
        x.shape == y.shape
        and x.min() >= 0
        and y.min() >= 0
        and max(x.max(), y.max()) < V
    )
    assert np.array_equal(x[1:], y[:-1])
    print(split, x.size, "targets shift ok")
N = d["x_train"].size // 32
A = d["x_val"].size
runs = defaultdict(lambda: defaultdict(list))
for fname, horizon in [("lm", 16), ("budget", 23)]:
    with (root / (fname + ".csv")).open() as f:
        for row in DictReader(f):
            key = (fname, row.pop("mode"))
            seed = int(row.pop("seed"))
            runs[key][seed].append({k: float(v) if v else None for k, v in row.items()})
    for (source, mode), data in runs.items():
        if source != fname:
            continue
        assert set(data) == {0, 1, 2}
        for seed, rows in data.items():
            assert len(rows) == horizon
            h = 128 if mode == "full" else 32
            history = []
            chars = tr = ev = 0
            t = 0
            for i, r in enumerate(rows):
                assert r["check"] == i + 1 and t < r["seconds"]
                t = r["seconds"]
                if h < 128 and (
                    (mode == "scheduled" and i in (5, 10))
                    or (
                        mode == "adaptive"
                        and len(history) >= 3
                        and 1 - history[-1] / history[-3] <= 0.05
                    )
                ):
                    ev += sum(512 * z * (z + V) for z in (h, h * 2))
                    h *= 2
                    history = []
                assert h == r["width"]
                history.append(r["val_BPC"])
                batch = (N // 8 + int(i % 8 < N % 8)) * 32
                chars += batch
                tr += 6 * batch * h * (V + h)
                ev += 2 * A * h * (V + h)
                assert (
                    chars == r["chars"]
                    and tr / 1e9 == r["train_GFLOP"]
                    and ev / 1e9 == r["eval_GFLOP"]
                )
                r["g"] = (tr + ev) / 1e9
                assert (r["test_BPC"] is not None) == (i == horizon - 1)
                if fname == "budget" and i < 16:
                    ref = runs["lm", "adaptive"][seed][i]
                    assert all(
                        ref[k] == v
                        for k, v in r.items()
                        if k not in ["seconds", "test_BPC"]
                    )
        print(
            source,
            mode,
            "end mean",
            [
                mean(rr[-1][k] for rr in data.values())
                for k in ["chars", "g", "seconds", "test_BPC"]
            ],
        )
F, S, D, L = [runs["lm", m] for m in ["full", "scheduled", "adaptive"]] + [
    runs["budget", "adaptive"]
]
for comp, ref in [(L, F), (D, F), (D, S)]:
    for metric in ["test_BPC", "seconds", "g"]:
        vals = [comp[i][-1][metric] - ref[i][-1][metric] for i in range(3)]
        print(
            metric,
            np.round(vals, 6),
            "mean",
            round(mean(vals), 6),
            "sd",
            round(stdev(vals), 6),
            "relative %",
            round(100 * mean(vals) / mean(seq[-1][metric] for seq in ref.values()), 4),
        )
for goal in (3.40, 3.20, 3.10, 3.0, 2.95, 2.9):
    print("target", goal)

    def hits(group):
        return [
            next((row for row in group[i] if row["val_BPC"] <= goal), None)
            for i in range(3)
        ]

    base = hits(F)
    avg = lambda group, k: mean(r[k] for r in group)
    for label, group in [("full", F), ("extended", L), ("short", D), ("scheduled", S)]:
        a = hits(group)
        if None in a:
            continue
        print(
            label,
            "checks",
            [int(row["check"]) for row in a],
            "GFLOP,seconds",
            np.round([avg(a, k) for k in ["g", "seconds"]], 5),
            "saved %",
            np.round(
                [100 * (1 - avg(a, k) / avg(base, k)) for k in ["g", "seconds"]], 4
            ),
            "time saved per seed %",
            np.round(
                [100 * (1 - r["seconds"] / b["seconds"]) for r, b in zip(a, base)], 3
            ),
        )
for label, group in [("full", F), ("extended", L)]:
    rows = [
        max([r for r in group[i] if r["seconds"] <= 10], key=lambda r: r["check"])
        for i in range(3)
    ]
    print(
        label,
        "10s",
        [(r["check"], r["val_BPC"]) for r in rows],
        mean(r["val_BPC"] for r in rows),
    )
with (root / "pretrained.csv").open() as f:
    assert {
        row["axes"]: float(row["accuracy_pct"])
        for row in DictReader(f)
        if row["model"] == "mlp" and float(row["scale"]) in (0.5, 1)
    } == dict(original=96.57, input=80.01, pixels=96.13, shuffled=77.53, mid=35.42)
print("MNIST MLP CSV agrees with the article. No model inference done.")
