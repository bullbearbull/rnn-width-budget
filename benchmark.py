"""Measure independent RNN runs on Linux. One BLAS thread per worker."""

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

INTERVAL = 0.05
RUNS = ("full-serial", "adaptive-serial", "full-parallel", "adaptive-parallel")
# Rotate both the order of modes and the order of serial vs parallel execution.
ORDERS = ((0, 1, 3, 2), (2, 3, 1, 0), (1, 2, 0, 3))


def worker(mode, seed, path):
    from threadpoolctl import threadpool_limits

    from lm import run
    from run import CAP, HEADER

    records = []

    def snapshot(row):
        records.append(
            (time.perf_counter(), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        )

    with threadpool_limits(1):
        rows = run(seed, mode, checks=160, cap=CAP, on_check=snapshot)
    with path.open("x", newline="") as file:
        out = csv.writer(file, lineterminator="\n")
        out.writerow(HEADER + ["stamp", "peak_rss_kib"])
        for row, (stamp, peak) in zip(rows, records, strict=True):
            out.writerow([*row, stamp, peak])


def pss(pid):
    # PSS apportions shared pages between processes, unlike a sum of RSS.
    try:
        with open(f"/proc/{pid}/smaps_rollup") as f:
            for line in f:
                if line.startswith("Pss:"):
                    return int(line.split()[1])
    except (ProcessLookupError, FileNotFoundError):
        return None
    return None


def measure(pair, condition, out):
    mode, policy = condition.split("-")
    seeds = (pair * 2, pair * 2 + 1)
    groups = [seeds] if policy == "parallel" else [[s] for s in seeds]
    samples = []
    paths = {s: out / f"{condition}-{s}.csv" for s in seeds}
    start = time.perf_counter()
    for group in groups:
        jobs = {
            s: subprocess.Popen(
                [sys.executable, __file__, "--worker", mode, str(s), str(paths[s])],
                env={
                    **os.environ,
                    "OPENBLAS_NUM_THREADS": "1",
                    "OMP_NUM_THREADS": "1",
                    "MKL_NUM_THREADS": "1",
                },
                stdout=subprocess.DEVNULL,
            )
            for s in group
        }
        while True:
            running = {s: job for s, job in jobs.items() if job.poll() is None}
            if not running:
                break
            stamp = time.perf_counter()
            reads = {s: pss(job.pid) for s, job in running.items()}
            if all(x is not None and x > 0 for x in reads.values()):
                samples.append((stamp, reads))
            time.sleep(INTERVAL)
        for job in jobs.values():
            if job.returncode:
                raise RuntimeError(f"worker failed: {job.returncode}")
    elapsed = time.perf_counter() - start
    tracks = {}
    for s, path in paths.items():
        with path.open() as f:
            tracks[s] = list(csv.DictReader(f))

    def peak(early):
        # Only include times when every worker in this batch was training.
        values = []
        for stamp, reads in samples:
            if len(reads) != len(groups[0]):
                continue
            if all(
                float(tracks[s][0]["stamp"]) - float(tracks[s][0]["seconds"])
                <= stamp
                <= float(tracks[s][5 if early else -1]["stamp"])
                for s in reads
            ):
                values.append(sum(reads.values()))
        return max(values), len(values)

    early, n6 = peak(True)
    total, n = peak(False)
    # Store times relative to launch, not the host's monotonic clock.
    for s, rows in tracks.items():
        for row in rows:
            row["stamp"] = round(float(row["stamp"]) - start, 6)
        with paths[s].open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print(pair, condition, round(elapsed, 2), early, total, flush=True)
    return [pair, condition, elapsed, early, total, n6, n]


def main(out):
    import numpy as np
    from threadpoolctl import threadpool_info

    out.mkdir(parents=True, exist_ok=False)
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
        "sample_interval_s": INTERVAL,
    }
    (out / "environment.json").write_text(json.dumps(meta, indent=2) + "\n")
    with (out / "pairs.csv").open("x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "pair",
                "condition",
                "elapsed_s",
                "early_pss_kib",
                "peak_pss_kib",
                "early_samples",
                "samples",
            ]
        )
        for pair, order in enumerate(ORDERS):
            for i in order:
                writer.writerow(measure(pair, RUNS[i], out))
                f.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", nargs=3, help=argparse.SUPPRESS)
    parser.add_argument("--out", type=Path, default=Path("runs/benchmark"))
    args = parser.parse_args()
    if args.worker:
        mode, seed, path = args.worker
        worker(mode, int(seed), Path(path))
    else:
        main(args.out)
