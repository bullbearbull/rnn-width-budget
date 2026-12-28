"""Offline sensitivity audit at update 540, separate from benchmark costs."""

import os

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"

import argparse
import csv
import json
from pathlib import Path

import core
import numpy as np
import policy
import study


def replay(seed, train, folder):
    ids = (
        np.random.default_rng(100 + seed)
        .permutation(len(train[0]))[: 540 * core.B]
        .reshape(540, core.B)
    )
    bank = core.Bank(seed, 32)
    for i, n in enumerate((32, 128, 256)):
        bank.split(n)
        core.train_window(
            bank.params(), train, ids[180 * i : 180 * (i + 1)], 0, n, False, None
        )

    def probe(noise_seed, end):
        er, ec = policy.noise(noise_seed, 0, 256, np.float32)
        return policy.rank(
            bank.params(), np.arange(256), er, ec, train, ids[end - policy.PROBES : end]
        )

    a = probe(seed, 540)
    reference = json.loads((folder / f"high-{seed}.json").read_text())[0]
    np.testing.assert_allclose(a, reference["scores"], atol=1e-10, rtol=1e-5)
    top = set(np.argsort(a)[-policy.PICKS :])
    assert top == set(reference["chosen"])

    def ranks(x):
        return np.argsort(np.argsort(x))

    out = []
    for tag, b in [
        ("new_noise", probe(seed + 1000, 540)),
        ("other_batches", probe(seed, 536)),
    ]:
        out.append(
            [
                seed,
                tag,
                len(top & set(np.argsort(b)[-policy.PICKS :])),
                np.corrcoef(ranks(a), ranks(b))[0, 1],
            ]
        )
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("datasets/characters.npz"))
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    args = ap.parse_args()
    train, _, _ = study.load(args.data)
    seeds = json.loads((args.runs / "environment.json").read_text())["seeds"]
    with (args.runs / "stability.csv").open("x", newline="") as fp:
        writer = csv.writer(fp, lineterminator="\n")
        writer.writerow(["seed", "change", "overlap_of_32", "spearman"])
        for i in range(seeds):
            rows = replay(i, train, args.runs)
            writer.writerows(rows)
            fp.flush()
            print(rows, flush=True)
