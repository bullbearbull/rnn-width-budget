"""Fit additive-one unigram predictors to exactly the examples used for training."""

import argparse
from pathlib import Path

from study import B, V, load, np

parser = argparse.ArgumentParser()
parser.add_argument("--data", type=Path, default=Path("datasets/characters.npz"))
train, _, test = load(parser.parse_args().data)
for steps in (200, 400, 800):
    scores = []
    for seed in range(3):
        order = np.random.default_rng(seed + 100).permutation(len(train[0]))
        labels = train[1][order[: B * steps]].ravel()
        counts = np.bincount(labels, minlength=V) + 1
        scores.append(float(-np.log2((counts / counts.sum())[test[1]]).mean()))
    print(steps, scores, np.mean(scores))
