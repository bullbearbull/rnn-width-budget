"""Compare three exits on a user-supplied context. Target is four positions ahead."""

import argparse
from pathlib import Path

import model as m
import numpy as np

VOCAB = "\n !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"


def load(path):
    blocks = m.init("shared", 0)
    with np.load(path, allow_pickle=False) as data:
        for i, block in enumerate(blocks):
            for j, w in enumerate(block):
                w[:] = data[f"w{i}_{j}"]
        return blocks, bool(data["shared"])


def predict(blocks, text, shared=True):
    x = np.array([VOCAB.index(c) for c in text])
    states = [np.zeros((1, len(b)), dtype=b.dtype) for _, b, *_ in blocks]
    for token in x:
        for i, (a, b, *_) in enumerate(blocks):
            v = a[token] + b
            if i:
                v = v + 0.5 * m.lift(states[i - 1])
            states[i] = np.tanh(v + m.rec(blocks, i, states[i], shared))
    logits = 0
    for h, (_, _, c, d, *_) in zip(states, blocks, strict=True):
        logits = logits + h @ c + d
        p = np.exp(logits - logits.max())
        yield p.ravel() / p.sum()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("text", nargs="?", default="To be, or not to be")
    ap.add_argument("--weights", type=Path, default=Path("budget/example.npz"))
    args = ap.parse_args()
    if not 1 <= len(args.text) <= 32 or set(args.text) - set(VOCAB):
        ap.error(f"Expected 1 to 32 characters drawn from {VOCAB!r}")
    print(f"{args.text!r} + [3 hidden characters] + ?")
    blocks, shared = load(args.weights)
    for width, p in zip(
        m.WIDTHS,
        predict(blocks, args.text, shared),
        strict=True,
    ):
        print(
            width, "  ".join(f"{VOCAB[j]!r} {p[j]:.1%}" for j in p.argsort()[::-1][:5])
        )
