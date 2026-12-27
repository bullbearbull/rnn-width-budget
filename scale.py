"""Wider RNNs and direct multi-step character prediction on Linux."""

import argparse
import csv
import json
import os
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

from benchmark import pss

# name: horizon, final width, growth policy
CASES = {
    "next": (1, 512, "full"),
    "small": (4, 128, "full"),
    "wide": (4, 512, "full"),
    "grow": (4, 512, "adaptive"),
}
STEPS = 12
BLOCKS = 640
EVAL = 512
INTERVALS = 43
PERIOD = 0.04
RATE = 0.001
GOALS = (4.80, 4.70)
CAP = STEPS * (6 * BLOCKS + 2 * EVAL) * 32 * 512 * (512 + 65)


def shift(split, horizon):
    """Same input blocks for both horizons. Never cross a split boundary."""
    x = split[0].ravel()
    end = (len(x) - 4) // 32 * 32
    return x[:end].reshape(-1, 32), x[horizon : horizon + end].reshape(-1, 32)


def corpus_for(horizon):
    import numpy as np

    import lm

    tr, va, te = (shift(split, horizon) for split in (lm.train, lm.val, lm.test))
    # The same validation windows in all runs. Training order varies by seed.
    ids = np.random.default_rng(2026).permutation(len(va[0]))[:EVAL]
    return (tuple(a[: INTERVALS * BLOCKS] for a in tr), tuple(a[ids] for a in va), te)


def worker(case, seed, path, start):
    import numpy as np
    from threadpoolctl import threadpool_limits

    from lm import run
    from run import HEADER

    horizon, width, mode = CASES[case]
    corpus = corpus_for(horizon)
    counts = np.bincount(corpus[0][1].ravel(), minlength=65) + 1
    unigram = -np.log2((counts / counts.sum())[corpus[2][1]]).mean()
    records = []

    def track(row):
        records.append(
            (
                time.perf_counter() - start,
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            )
        )

    with threadpool_limits(1):
        rows = run(
            seed,
            mode,
            checks=INTERVALS if mode == "adaptive" else STEPS,
            cap=CAP,
            on_check=track,
            corpus=corpus,
            max_width=width,
            eval_batch=64,
            learning_rate=RATE,
            intervals=INTERVALS,
        )
    with path.open("x", newline="") as fp:
        out = csv.writer(fp, lineterminator="\n")
        out.writerow(HEADER + ["stamp", "peak_rss_kib", "unigram_test"])
        for row, (stamp, peak) in zip(rows, records, strict=True):
            out.writerow([*row, round(stamp, 6), peak, unigram])


def measure(root, case, seeds):
    tag = case + "-" + "".join(map(str, seeds))
    start = time.perf_counter()
    workers = [
        subprocess.Popen(
            [
                sys.executable,
                __file__,
                "--worker",
                case,
                str(i),
                str(root / f"{tag}-{i}.csv"),
                str(start),
            ],
            stdout=subprocess.DEVNULL,
            env={
                **os.environ,
                "OPENBLAS_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "OMP_NUM_THREADS": "1",
            },
        )
        for i in seeds
    ]
    samples = []
    while any(p.poll() is None for p in workers):
        now = time.perf_counter() - start
        obs = [pss(p.pid) for p in workers]
        if all(obs):
            samples.append([round(now, 6), *obs])
        time.sleep(PERIOD)
    elapsed = time.perf_counter() - start
    if any(p.wait() for p in workers):
        raise RuntimeError(tag)
    with (root / f"{tag}-memory.csv").open("x", newline="") as fp:
        writer = csv.writer(fp, lineterminator="\n")
        writer.writerow(["stamp"] + [f"pss_kib_{i}" for i in seeds])
        writer.writerows(samples)
    print(tag, round(elapsed, 2), flush=True)
    return tag, elapsed


def benchmark(root):
    import numpy as np
    from threadpoolctl import threadpool_info

    root.mkdir(parents=True, exist_ok=False)
    meta = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "blas": [
            [x["internal_api"], x["version"], x["architecture"]]
            for x in threadpool_info()
        ],
        "cpu": next(
            line.split(":", 1)[1].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        ),
        "quota": Path("/sys/fs/cgroup/cpu.max").read_text().strip(),
        "sample_interval_s": PERIOD,
        "goals": GOALS,
        "cap": CAP,
        "learning_rate": RATE,
    }
    (root / "environment.json").write_text(json.dumps(meta, indent=2) + "\n")
    with (root / "times.csv").open("x", newline="") as fp:
        writer = csv.writer(fp, lineterminator="\n")
        writer.writerow(["tag", "elapsed_s"])
        for i, order in enumerate(
            [
                ("wide", "grow", "small", "next"),
                ("next", "small", "grow", "wide"),
                ("small", "wide", "next", "grow"),
            ]
        ):
            for case in order:
                writer.writerow(measure(root, case, [i]))
                fp.flush()
        for case in ("grow", "wide"):
            writer.writerow(measure(root, case, [0, 1]))
            fp.flush()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("runs/scale"))
    ap.add_argument("--worker", nargs=4, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.worker:
        case, i, path, origin = args.worker
        worker(case, int(i), Path(path), float(origin))
    else:
        benchmark(args.out)
