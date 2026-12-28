"""Paired CPU comparison with equal data and near-equal training matmul budgets."""

import os

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"

import argparse
import csv
import json
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

import core
import numpy as np
from core import MAX, B, T, V

# Name: total updates, number of windows per stage. One means train all.
CASES = {
    "wide": (200, (1, 1, 1, 1)),
    "dense_ties": (200, (1, 1, 1, 1)),
    "packed": (200, (1, 1, 1, 1)),
    "last10": (200, (1, 1, 1, 10)),
    "half10": (200, (1, 1, 2, 10)),
    "packed_long": (580, (1, 1, 1, 1)),
    "last10_long": (720, (1, 1, 1, 10)),
    "half10_long": (760, (1, 1, 2, 10)),
}


DEFAULT_MODES = list(CASES)
CASES["full720"] = (720, (1, 1, 1, 1))
CASES.update({"fixed256": (720, (1, 1, 1, 1)), "hold256": (720, (1, 1, 1, 1))})


def load(path):
    with np.load(path) as z:
        assert len(z["vocab"]) == V

        def split(key):
            seq = z["x_" + key].ravel().astype(np.uint8)
            size = (len(seq) - 4) // T * T
            return seq[:size].reshape(-1, T), seq[4 : 4 + size].reshape(-1, T)

        return split("train"), split("val"), split("test")


def score(pair, w):
    x, y = pair
    loss = 0
    for i in range(0, len(x), B):
        target = y[i : i + B].T.ravel()
        p = core.forward(x[i : i + B], w)[1]
        loss -= np.log2(p[np.arange(len(target)), target].astype(float)).sum()
    return loss / y.size


def run(mode, seed, path, out):
    train, val, test = load(path)
    val = tuple(v[:128] for v in val)
    steps, parts = CASES[mode]
    ids = (
        np.random.default_rng(100 + seed)
        .permutation(len(train[0]))[: B * steps]
        .reshape(4, -1, B)
    )
    widths = (MAX,) * 4 if mode == "wide" else (32, 128, 256, MAX)
    if mode == "fixed256":
        widths = (256,) * 4
    elif mode == "hold256":
        widths = (32, 128, 256, 256)
    bank = core.Bank(seed, widths[0], capacity=256 if mode == "fixed256" else MAX)
    dense = mode == "dense_ties"
    elapsed = ops = 0
    records = []
    optim = None
    for stage, (n, chunks, pieces) in enumerate(
        zip(widths, ids, parts, strict=True), 1
    ):
        now = time.perf_counter()
        core.OPS = 0
        if bank.n != n:
            optim = None
            bank.split(n)
        w = bank.params()
        sizes = []
        assert len(chunks) % pieces == 0
        for i, chunk in enumerate(np.split(chunks, pieces)):
            if pieces > 1:
                optim = None
            optim, active = core.train_window(
                w, train, chunk, n * i // pieces, n * (i + 1) // pieces, dense, optim
            )
            sizes.append(active)
        elapsed += time.perf_counter() - now
        ops += core.OPS
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        rss = int(
            next(
                line.split()[1]
                for line in Path("/proc/self/status").read_text().splitlines()
                if line.startswith("VmRSS:")
            )
        )
        records.append(
            {
                "mode": mode,
                "seed": seed,
                "stage": stage,
                "steps": stage * len(chunks),
                "width": n,
                "block": (bank.capacity // n) ** 2,
                "computed_width": MAX if dense else n,
                "windows": pieces,
                "min_active": min(sizes),
                "max_active": max(sizes),
                "representatives": sum(sizes),
                "seconds": elapsed,
                "gflop": ops / 1e9,
                "peak_kib": peak,
                "current_kib": rss,
                "val_bpc": score(val, w),
                "test_bpc": "",
            }
        )
    records[-1]["test_bpc"] = score(test, w)
    with (out / f"{mode}-{seed}.csv").open("x", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(records[-1]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    print(
        mode,
        seed,
        round(elapsed, 3),
        round(ops / 1e9, 3),
        round(peak / 1024, 2),
        round(records[-1]["test_bpc"], 5),
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("runs"))
    ap.add_argument("--data", type=Path, default=Path("datasets/characters.npz"))
    ap.add_argument("--modes", nargs="+", choices=CASES, default=DEFAULT_MODES)
    ap.add_argument("--worker", type=int, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.worker is not None:
        run(args.modes[0], args.worker, args.data, args.out)
    else:
        from threadpoolctl import threadpool_info

        args.out.mkdir(parents=True, exist_ok=False)
        meta = {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "blas": [
                [
                    a[k]
                    for k in ("internal_api", "version", "architecture", "num_threads")
                ]
                for a in threadpool_info()
            ],
            "cpu": next(
                x
                for x in Path("/proc/cpuinfo").read_text().splitlines()
                if x.startswith("model name")
            ),
            "modes": args.modes,
        }
        (args.out / "environment.json").write_text(json.dumps(meta, indent=2) + "\n")
        for seed in range(3):
            i = seed * len(args.modes) // 3
            for mode in args.modes[i:] + args.modes[:i]:
                subprocess.run(
                    [
                        sys.executable,
                        __file__,
                        "--worker",
                        str(seed),
                        "--data",
                        str(args.data),
                        "--out",
                        str(args.out),
                        "--modes",
                        mode,
                    ],
                    check=True,
                )
