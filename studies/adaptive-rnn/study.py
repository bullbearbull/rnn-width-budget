"""Paired continuations from saved Adam + weight checkpoints. Linux CPU."""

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
import tempfile
import time
from pathlib import Path

import core
import numpy as np
import policy
from core import B, T, V

MODES = ("hold", "reset", "random", "high", "low")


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


def peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def save_state(path, bank, opt):
    step, moments = opt
    np.savez(
        path,
        step=step,
        **{f"w{i}": w for i, w in enumerate(bank.params())},
        **{f"a{i}": m for i, (m, _) in enumerate(moments)},
        **{f"b{i}": v for i, (_, v) in enumerate(moments)},
    )


def restore(path, bank, keep):
    with np.load(path) as z:
        for i, w in enumerate(bank.params()):
            w[:] = z[f"w{i}"]
        if keep:
            return int(z["step"]), [(z[f"a{i}"], z[f"b{i}"]) for i in range(5)]
    return None


def worker(mode, seed, path, out, checkpoint):
    train, val, test = load(path)
    val = tuple(x[:128] for x in val)
    ids = (
        np.random.default_rng(100 + seed)
        .permutation(len(train[0]))[: 720 * B]
        .reshape(720, B)
    )
    root = mode == "base"
    bank = core.Bank(seed, 32 if root else 256)
    opt = None if root else restore(checkpoint, bank, mode == "hold")
    labels = np.arange(256)
    records = []
    events = []
    stages = (
        [(0, 180, 32), (180, 360, 128), (360, 540, 256)]
        if root
        else [(540, 630, 256), (630, 720, 256)]
    )
    for i, (start, end, n) in enumerate(stages):
        core.OPS = 0
        begin = time.perf_counter()
        if root:
            opt = None
            bank.split(n)
        elif mode != "hold":
            opt = None
            if mode != "reset":
                labels, event = policy.choose(
                    bank,
                    labels,
                    mode,
                    seed,
                    i,
                    train,
                    ids[start - policy.PROBES : start],
                )
                events.append(event)
        selection_time = time.perf_counter() - begin if events else 0
        probe_ops = core.OPS
        opt, _ = core.train_window(
            bank.params(), train, ids[start:end], 0, bank.n, False, opt
        )
        elapsed = time.perf_counter() - begin
        rss = peak()
        records.append(
            {
                "seed": seed,
                "mode": mode,
                "steps": end,
                "width": bank.n,
                "step_seconds": elapsed,
                "selection_seconds": selection_time,
                "gflop": core.OPS / 1e9,
                "selection_gflop": probe_ops / 1e9,
                "peak_kib": rss,
                "val_bpc": score(val, bank.params()),
                "test_bpc": "",
            }
        )
    if root:
        save_state(checkpoint, bank, opt)
    else:
        records[-1]["test_bpc"] = score(test, bank.params())
    if events:
        (out / f"{mode}-{seed}.json").write_text(json.dumps(events, indent=2) + "\n")
    with (out / f"{mode}-{seed}.csv").open("x", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(records[-1]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    print(
        seed,
        mode,
        round(sum(r["step_seconds"] for r in records), 3),
        round(rss / 1024, 2),
        records[-1]["test_bpc"],
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("datasets/characters.npz"))
    ap.add_argument("--out", type=Path, default=Path("runs"))
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--worker", nargs=3, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.worker:
        name, seed, cache = args.worker
        worker(name, int(seed), args.data, args.out, Path(cache))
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
        }
        (args.out / "environment.json").write_text(json.dumps(meta, indent=2) + "\n")
        with tempfile.TemporaryDirectory() as tmp:
            for seed in range(args.seeds):
                i = (seed * 2) % len(MODES)
                for mode in ("base",) + MODES[i:] + MODES[:i]:
                    subprocess.run(
                        [
                            sys.executable,
                            __file__,
                            "--data",
                            str(args.data),
                            "--out",
                            str(args.out),
                            "--worker",
                            mode,
                            str(seed),
                            str(Path(tmp) / "checkpoint.npz"),
                        ],
                        check=True,
                    )
