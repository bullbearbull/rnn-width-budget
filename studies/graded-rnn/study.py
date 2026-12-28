"""Training benchmark. Each worker runs alone, with one BLAS thread."""

import os

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import argparse
import csv
import json
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

import model as m
import numpy as np

V, T, B = m.V, 32, 16
RATE = 0.002
MODES = ("wide", "grow", "dense", "factor", "shared", "window", "prefix")
EXTRA = ("zero", "zero_independent")
FIELDS = [
    "mode",
    "seed",
    "stage",
    "steps",
    "width",
    "depth",
    "active",
    "total",
    "seconds",
    "train_gflop",
    "peak_kib",
    "val_bpc",
    "test_bpc",
]


def load(path):
    with np.load(path) as z:
        assert len(z["vocab"]) == V

        def split(key):
            seq = z["x_" + key].ravel().astype(np.uint8)
            size = (len(seq) - 4) // T * T
            return seq[:size].reshape(-1, T), seq[4 : 4 + size].reshape(-1, T)

        return split("train"), split("val"), split("test")


def score(blocks, pair, shared, stop=None):
    x, y = pair
    total = 0
    for j in range(0, len(x), B):
        batch = x[j : j + B]
        total += (
            len(batch) * m.evaluate(blocks, batch, y[j : j + B], shared, stop=stop)[0]
        )
    return total / len(x) / np.log(2)


def update(weights, grads, state, step):
    rate = RATE * np.sqrt(1 - 0.999**step) / (1 - 0.9**step)
    for w, g, (a, b) in zip(weights, grads, state, strict=True):
        np.clip(g, -1, 1, out=g)
        a *= 0.9
        a += 0.1 * g
        b *= 0.999
        b += 0.001 * g * g
        w -= rate * a / (np.sqrt(b) + 1e-8)


def stage_train(blocks, sel, stop, shared, train, ids, optim):
    weights = list(m.views(blocks, sel))
    if optim is None:
        optim = (0, [(np.zeros_like(w), np.zeros_like(w)) for w in weights])
    step, state = optim
    for idx in ids:
        step += 1
        _, grads = m.evaluate(blocks, train[0][idx], train[1][idx], shared, sel, stop)
        update(weights, grads, state, step)
    return step, state


def run(mode, seed, path, out, steps):
    train, val, test = load(path)
    val = tuple(x[:128] for x in val)
    widths = {"wide": (512,), "grow": (128,)}.get(mode, m.WIDTHS)
    blocks = m.init(mode, seed, widths)
    if mode in EXTRA:
        for block in blocks[1:]:
            block[2].fill(0)
    shared = mode in ("shared", "window", "prefix", "zero")
    partial = mode in ("window", "prefix", *EXTRA)
    ids = (
        np.random.default_rng(seed + 100)
        .permutation(len(train[0]))[: steps * B]
        .reshape(10, -1, B)
    )
    rng = np.random.default_rng(300 + seed)
    elapsed = ops = 0
    optim = None
    hist, rows = [], []
    for stage, chunk in enumerate(ids):
        start = time.perf_counter()
        m.OPS = 0
        if (
            mode == "grow"
            and len(blocks[0][1]) < 512
            and len(hist) >= 3
            and hist[-1] >= 0.95 * hist[-3]
        ):
            blocks = [m.grow(blocks[0], rng)]
            hist.clear()
            optim = None
        sel = m.selection(blocks, stage if partial else None)
        stop = max(sel) + 1 if mode in ("prefix", *EXTRA) else len(blocks)
        optim = stage_train(blocks, sel, stop, shared, train, chunk, optim)
        if partial:
            optim = None
        elapsed += time.perf_counter() - start
        ops += m.OPS
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        hist.append(score(blocks, val, shared))
        active = sum(w.size for w in m.views(blocks, sel))
        rows.append(
            [
                mode,
                seed,
                stage + 1,
                (stage + 1) * len(chunk),
                len(blocks[stop - 1][1]),
                stop,
                active,
                m.count(blocks),
                elapsed,
                ops / 1e9,
                peak,
                hist[-1],
                "",
            ]
        )
    rows[-1][-1] = score(blocks, test, shared)
    if mode in EXTRA:
        with (out / f"{mode}-{seed}.exits").open("x", newline="") as fp:
            writer = csv.writer(fp, lineterminator="\n")
            writer.writerow(["depth", "test_bpc", "forward_gflop"])
            for depth in range(1, 4):
                m.OPS = 0
                bpc = score(blocks, test, shared, depth)
                writer.writerow([depth, bpc, m.OPS / 1e9])
            assert bpc == rows[-1][-1]
        if seed == 0 and (shared or steps == 480):
            np.savez_compressed(
                out / ("example.npz" if shared else "independent.npz"),
                shared=shared,
                **{
                    f"w{i}_{j}": w
                    for i, b in enumerate(blocks)
                    for j, w in enumerate(b)
                },
            )
    print(rows[-1], flush=True)
    with (out / f"{mode}-{seed}.csv").open("x", newline="") as fp:
        writer = csv.writer(fp, lineterminator="\n")
        writer.writerow(FIELDS)
        writer.writerows(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("datasets/characters.npz"))
    ap.add_argument("--out", type=Path, default=Path("runs"))
    ap.add_argument("--modes", nargs="+", choices=MODES + EXTRA, default=MODES)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--worker", type=int, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.worker is not None:
        run(args.modes[0], args.worker, args.data, args.out, args.steps)
    else:
        from threadpoolctl import threadpool_info

        assert 0 < args.steps <= 1740 and args.steps % 10 == 0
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
            "steps": args.steps,
        }
        (args.out / "environment.json").write_text(json.dumps(meta, indent=2) + "\n")
        for seed in range(3):
            k = len(args.modes) * seed // 3
            for mode in args.modes[k:] + args.modes[:k]:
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
                        "--steps",
                        str(args.steps),
                        "--modes",
                        mode,
                    ],
                    check=True,
                )
