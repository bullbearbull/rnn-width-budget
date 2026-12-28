"""Paired width trials with a fixed logical 512-wide parameter bank, Linux."""

import os

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import argparse
import copy
import csv
import json
import platform
import resource
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import core
import numpy as np
from core import B, T, V

WIDTHS = (32, 128, 256, 512)
CHUNK = 60
BLOCKS = 12
MIN_GAIN = 0.01
ACCEPT = 0.005
MODES = ("trial", "schedule", "plateau", "fixed128")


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


def larger(n):
    return WIDTHS[WIDTHS.index(n) + 1]


def stagnant(history):
    return len(history) >= 2 and history[-2] - history[-1] < MIN_GAIN


def prefer_split(same, expanded):
    return bool(np.isfinite(expanded) and same - expanded >= ACCEPT)


def execute(bank, opt, target, train, ids, val):
    start = perf_counter()
    before = core.OPS
    if bank.n != target:
        bank.split(target)
        opt = None
    opt, _ = core.train_window(bank.params(), train, ids, 0, target, False, opt)
    middle = perf_counter()
    result = score(val, bank.params())
    return opt, {
        "width": target,
        "bpc": float(result),
        "train_s": middle - start,
        "val_s": perf_counter() - middle,
        "ops": core.OPS - before,
    }


def trial(bank, opt, train, ids, val):
    """Only a compact weight snapshot is needed before training the incumbent.
    Its optimizer stays with that branch. The split branch always starts fresh.
    """
    n = bank.n
    rng = copy.deepcopy(bank.rng.bit_generator.state)
    saved = [v.copy() for v in bank.params()]
    current_opt, stay = execute(bank, opt, n, train, ids, val)
    current = [v.copy() for v in bank.params()]
    for v, orig in zip(bank.params(), saved, strict=True):
        v[:] = orig
    del saved
    growth_opt, grow = execute(bank, None, larger(n), train, ids, val)
    if prefer_split(stay["bpc"], grow["bpc"]):
        return growth_opt, grow, stay
    bank.n = n
    bank.rng.bit_generator.state = rng
    for v, old in zip(bank.params(), current, strict=True):
        v[:] = old
    return current_opt, stay, grow


def run(mode, seed, path, out):
    train, val, test = load(path)
    val = tuple(u[:128] for u in val)
    ids = (
        np.random.default_rng(seed + 100)
        .permutation(len(train[0]))[: BLOCKS * CHUNK * B]
        .reshape(BLOCKS, CHUNK, B)
    )
    fixed = {"fixed32": 32, "fixed128": 128}.get(mode)
    bank = core.Bank(seed, fixed or 32, capacity=fixed or 512)
    opt = None
    history = []
    records = []
    for i, chunk in enumerate(ids):
        core.OPS = 0
        start = perf_counter()
        n = bank.n
        trigger = n < 512 and stagnant(history) and mode in ("trial", "plateau")
        loser = None
        if mode == "trial" and trigger:
            opt, win, loser = trial(bank, opt, train, chunk, val)
        else:
            if mode == "schedule":
                target = (32, 128, 256, 256)[i // 3]
            elif trigger:
                target = larger(n)
            else:
                target = n
            if target != n:
                opt = None
            opt, win = execute(bank, opt, target, train, chunk, val)
        if bank.n != n:
            history = []
        history.append(win["bpc"])
        elapsed = perf_counter() - start
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        assert core.OPS == win["ops"] + (loser["ops"] if loser else 0)
        records.append(
            {
                "mode": mode,
                "seed": seed,
                "steps": (i + 1) * CHUNK,
                "start_width": n,
                "width": bank.n,
                "trigger": int(trigger),
                "val_bpc": win["bpc"],
                "other_width": loser["width"] if loser else "",
                "other_val_bpc": loser["bpc"] if loser else "",
                "winner_train_s": win["train_s"],
                "winner_val_s": win["val_s"],
                "other_train_s": loser["train_s"] if loser else 0,
                "other_val_s": loser["val_s"] if loser else 0,
                "total_s": elapsed,
                "winner_ops": win["ops"],
                "total_ops": core.OPS,
                "peak_kib": rss,
                "test_bpc": "",
            }
        )
    records[-1]["test_bpc"] = float(score(test, bank.params()))
    with (out / f"{mode}-{seed}.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    print(
        mode,
        seed,
        [r["width"] for r in records],
        sum(r["trigger"] for r in records),
        round(sum(r["total_s"] for r in records), 2),
        round(rss / 1024, 2),
        round(records[-1]["test_bpc"], 5),
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("datasets/characters.npz"))
    ap.add_argument("--out", type=Path, default=Path("runs"))
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    ap.add_argument("--suite", choices=("main", "small", "long"), default="main")
    args = ap.parse_args()
    if args.suite == "small":
        MODES = ("fixed32",)
    if args.suite == "long":
        MODES = ("trial", "fixed32", "fixed128")
        BLOCKS = 24
    if args.worker:
        name, seed = args.worker
        run(name, int(seed), args.data, args.out)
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
            "modes": MODES,
            "seeds": args.seeds,
            "chunk": CHUNK,
            "blocks": BLOCKS,
            "min_gain": MIN_GAIN,
            "accept": ACCEPT,
        }
        (args.out / "environment.json").write_text(json.dumps(meta, indent=2) + "\n")
        for seed in range(args.seeds):
            i = seed % len(MODES)
            for name in MODES[i:] + MODES[:i]:
                subprocess.run(
                    [
                        sys.executable,
                        __file__,
                        "--data",
                        str(args.data),
                        "--out",
                        str(args.out),
                        "--suite",
                        args.suite,
                        "--worker",
                        name,
                        str(seed),
                    ],
                    check=True,
                )
