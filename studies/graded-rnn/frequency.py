"""Add-one character frequency baseline on the exact training targets."""

import argparse
from pathlib import Path

import numpy as np
from study import B, V, load


def frequency(path, steps):
    train, _, test = load(path)
    scores = []
    for seed in range(3):
        ids = np.random.default_rng(seed + 100).permutation(len(train[0]))[: steps * B]
        counts = np.bincount(train[1][ids].ravel(), minlength=V) + 1
        scores.append(-np.log2((counts / counts.sum())[test[1]]).mean())
    print(steps, np.array(scores), np.mean(scores))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("datasets/characters.npz"))
    args = ap.parse_args()
    for steps in (200, 360, 480):
        frequency(args.data, steps)
