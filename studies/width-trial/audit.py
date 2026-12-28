"""Replay the short trial policy and audit both candidates on unused validation text."""

import os

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
import copy
import csv
import json
from pathlib import Path

import core
import numpy as np
import study


def replay(train, val, seed, folder):
    with (folder / f"trial-{seed}.csv").open() as f:
        log = list(csv.DictReader(f))
    gate = tuple(a[:128] for a in val)
    unseen = tuple(a[128:] for a in val)
    ids = (
        np.random.default_rng(seed + 100)
        .permutation(len(train[0]))[: len(log) * 60 * core.B]
        .reshape(len(log), 60, core.B)
    )
    bank = core.Bank(seed, 32)
    opt = None
    events = []
    for row, idx in zip(log, ids, strict=True):
        n = bank.n
        assert n == int(row["start_width"])
        trial = bool(row["other_width"])
        if trial:
            child = copy.deepcopy(bank)
            grown, g = study.execute(child, None, study.larger(n), train, idx, gate)
        opt, s = study.execute(bank, opt, n, train, idx, gate)
        if trial:
            take = study.prefer_split(s["bpc"], g["bpc"])
            assert take == (n != int(row["width"]))
            wide = study.score(unseen, child.params())
            narrow = study.score(unseen, bank.params())
            events.append(
                {
                    "seed": seed,
                    "steps": row["steps"],
                    "width": n,
                    "expanded": child.n,
                    "accepted": int(take),
                    "gate_gain": s["bpc"] - g["bpc"],
                    "audit_stay": narrow,
                    "audit_grow": wide,
                    "audit_gain": narrow - wide,
                    "audit_targets": unseen[0].size,
                }
            )
            if take:
                bank, opt, s = child, grown, g
        np.testing.assert_allclose(s["bpc"], float(row["val_bpc"]), rtol=0, atol=1e-6)
    return events


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("datasets/characters.npz"))
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--out", type=Path, default=Path("audit.csv"))
    args = ap.parse_args()
    train, val, _ = study.load(args.data)
    n = json.loads((args.runs / "environment.json").read_text())["seeds"]
    events = []
    for seed in range(n):
        events.extend(replay(train, val, seed, args.runs))
        print(seed, len(events), flush=True)
    with args.out.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(events[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(events)
