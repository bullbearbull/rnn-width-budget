"""CPU pilot. Run from this directory using the parent experiment's prepared archive."""

import os

for env in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[env] = "1"
import argparse
import csv
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

V, T, B = 65, 32, 16
UNITS = (135, 99, 81, 70, 62, 57, 52, 49, 46, 44)
STEPS = 200
RATE = 0.002
MODES = ("joint", "window", "local")
FIELDS = [
    "mode",
    "seed",
    "stage",
    "steps",
    "features",
    "trainable",
    "total",
    "seconds",
    "peak_rss_kib",
    "val_bpc",
    "test_bpc",
]


def init(seed, units=UNITS, dtype=np.float32):
    rng = np.random.default_rng(seed)
    params = []
    d = V
    for r in units:

        def mat(m, n, gain):
            return (rng.standard_normal((m, n)) * gain / m**0.5).astype(dtype)

        params.append(
            [
                mat(d, r, 1),
                mat(r, r, 0.65),
                np.zeros(r, dtype),
                mat(r, V, 0.25),
                np.zeros(V, dtype),
            ]
        )
        d += r
    return params


def count(blocks):
    return sum(w.size for block in blocks for w in block)


def evaluate_batch(blocks, x, y, lo=0, hi=None, stop=None):
    """Forward through stop blocks. Return gradients for [lo, hi) only.

    The readout is a sum of block contributions. At full depth this
    is a linear classifier on the concatenated recurrent features.
    """
    if stop is None:
        stop = len(blocks)
    if hi is None:
        hi = stop
    assert 0 <= lo <= hi <= stop <= len(blocks)
    n, t = x.shape
    N = n * t
    dtype = blocks[0][0].dtype
    dims = [V] + [len(b[2]) for b in blocks[:stop]]
    bounds = np.cumsum(dims)
    features = np.empty((N, bounds[-1]), dtype=dtype)
    features[:, :V] = 0
    inds = np.arange(N)
    features[inds, x.T.ravel()] = 1
    logits = np.zeros((N, V), dtype=dtype)
    for i, (a, r, b, c, d) in enumerate(blocks[:stop]):
        beg, end = bounds[i : i + 2]
        h = features[:, beg:end]
        np.matmul(features[:, :beg], a, out=h)
        h += b
        for j in range(0, N, n):
            row = h[j : j + n]
            if j:
                row += h[j - n : j] @ r
            np.tanh(row, out=row)
        logits += h @ c + d
    logits -= logits.max(axis=1, keepdims=True)
    np.exp(logits, out=logits)
    logits /= logits.sum(axis=1, keepdims=True)
    targets = y.T.ravel()
    loss = -np.log(logits[inds, targets].astype(float)).mean()
    if lo == hi:
        return loss, []
    logits[inds, targets] -= 1
    logits /= N
    start = bounds[lo]
    delta = np.zeros((N, bounds[-1] - start), dtype=dtype)
    grads = []
    for i in reversed(range(lo, stop)):
        a, r, b, c, d = blocks[i]
        beg, end = bounds[i : i + 2]
        h = features[:, beg:end]
        du = delta[:, beg - start : end - start]
        du += logits @ c.T
        for j in range(N - n, -1, -n):
            row = du[j : j + n]
            row *= 1 - h[j : j + n] ** 2
            if j:
                du[j - n : j] += row @ r.T
        if i < hi:
            grads.append(
                [
                    features[:, :beg].T @ du,
                    h[:-n].T @ du[n:],
                    du.sum(0),
                    h.T @ logits,
                    logits.sum(0),
                ]
            )
        if i > lo:
            delta[:, : beg - start] += du @ a[start:].T
    return loss, grads[::-1]


def load(path):
    with np.load(path) as z:
        assert len(z["vocab"]) == V

        def split(key):
            seq = z["x_" + key].ravel().astype(np.uint8)
            size = (len(seq) - 4) // T * T
            return seq[:size].reshape(-1, T), seq[4 : 4 + size].reshape(-1, T)

        return split("train"), split("val"), split("test")


def score(params, pair, limit=None):
    x, y = pair
    length = min(len(x), limit or len(x))
    return (
        sum(
            evaluate_batch(params, x[i : i + B], y[i : i + B], 0, 0)[0]
            * len(x[i : i + B])
            for i in range(0, length, B)
        )
        / length
        / np.log(2)
    )


def adam(params, grads, mv, step):
    rate = RATE * np.sqrt(1 - 0.999**step) / (1 - 0.9**step)
    for ws, gs, states in zip(params, grads, mv, strict=True):
        for w, g, (m, v) in zip(ws, gs, states, strict=True):
            np.clip(g, -1, 1, out=g)
            m *= 0.9
            m += 0.1 * g
            v *= 0.999
            v += 0.001 * g * g
            w -= rate * m / (np.sqrt(v) + 1e-8)


def train_stage(params, mode, stage, train, ids, joint_state):
    lo, hi = (0, len(params)) if mode == "joint" else (stage, stage + 1)
    stop = hi if mode == "local" else len(params)
    active = params[lo:hi]
    state = (
        joint_state
        if joint_state is not None
        else [[(np.zeros_like(w), np.zeros_like(w)) for w in block] for block in active]
    )
    for j, idx in enumerate(ids, 1):
        _, grads = evaluate_batch(params, train[0][idx], train[1][idx], lo, hi, stop)
        adam(active, grads, state, j + stage * len(ids) if mode == "joint" else j)
    return state if mode == "joint" else None


def run(mode, seed, path, out, steps):
    train, val, test = load(path)
    params = init(seed)
    ids = (
        np.random.default_rng(seed + 100)
        .permutation(len(train[0]))[: steps * B]
        .reshape(len(params), -1, B)
    )
    elapsed = 0
    state = None
    rows = []
    for i, chunk in enumerate(ids):
        before = time.perf_counter()
        state = train_stage(params, mode, i, train, chunk, state)
        elapsed += time.perf_counter() - before
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        active = params if mode == "joint" else params[i : i + 1]
        # Every score uses all ten blocks, even for local training.
        validation = score(params, val, 64)
        rows.append(
            [
                mode,
                seed,
                i + 1,
                (i + 1) * len(chunk),
                V + sum(UNITS[: i + 1]),
                count(active),
                count(params),
                elapsed,
                rss,
                validation,
                "",
            ]
        )
    rows[-1][-1] = score(params, test)
    print(rows[-1], flush=True)
    with out.open("x", newline="") as fp:
        writer = csv.writer(fp, lineterminator="\n")
        writer.writerow(FIELDS)
        writer.writerows(rows)


def check():
    params = init(4, (8, 7, 6), np.float64)
    rng = np.random.default_rng(45)
    x, y = rng.integers(V, size=(2, 3, 5))
    for stop in (1, 2, 3):
        loss, full = evaluate_batch(params, x, y, 0, stop, stop)
        for i in range(stop):
            lw, g = evaluate_batch(params, x, y, i, i + 1, stop)
            assert lw == loss
            for w, grad, ref in zip(params[i], g[0], full[i], strict=True):
                np.testing.assert_allclose(grad, ref, atol=1e-12)
                direction = rng.normal(size=w.shape)
                eps = 1e-5
                orig = w.copy()
                w[:] = orig + eps * direction
                a = evaluate_batch(params, x, y, 0, 0, stop)[0]
                w[:] = orig - eps * direction
                b = evaluate_batch(params, x, y, 0, 0, stop)[0]
                w[:] = orig
                np.testing.assert_allclose(
                    (a - b) / (2 * eps), np.sum(direction * grad), atol=1e-8
                )
    for mode in ("window", "local"):
        for i in range(len(params)):
            prev = [[w.copy() for w in b] for b in params]
            train_stage(params, mode, i, (x, y), [np.arange(len(x))], None)
            for k, block in enumerate(params):
                assert any(
                    not np.array_equal(a, b) for a, b in zip(block, prev[k])
                ) == (i == k)
    print("Gradient and freezing checks passed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data", type=Path, default=Path("datasets/characters.npz")
    )
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--worker", nargs=3)
    parser.add_argument(
        "--longer",
        action="store_true",
        help="Run window for 400 steps and local for 800",
    )
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.worker:
        mode, seed, steps = args.worker
        run(mode, int(seed), args.data, args.out / f"{mode}-{seed}.csv", int(steps))
    else:
        check()
        if not args.check:
            args.out.mkdir(parents=True, exist_ok=False)
            order = ("local", "window") if args.longer else MODES
            for i in range(3):
                offset = i % len(order)
                for mode in order[offset:] + order[:offset]:
                    steps = (
                        {"local": 800, "window": 400}[mode] if args.longer else STEPS
                    )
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
                            str(i),
                            str(steps),
                        ],
                        check=True,
                    )
