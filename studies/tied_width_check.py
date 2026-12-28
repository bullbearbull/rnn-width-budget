"""From the rnn-width-budget repo with datasets/characters.npz, run this file.
Uses the original lm.py for the forward pass, BPTT and expansion at transitions.
"""

import os
import sys
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np

sys.path.insert(0, str(Path.cwd()))
import lm


def expand(w, k):
    """Each hidden unit has k identical copies. Only outgoing rows are divided."""
    a, r, b, c, d = w
    return [
        a.repeat(k, 1),
        r.repeat(k, 0).repeat(k, 1) / k,
        b.repeat(k),
        c.repeat(k, 0) / k,
        d.copy(),
    ]


def pullback(g, k):
    """Chain rule from a 512-wide dense implementation to the tied parameters."""
    a, r, b, c, d = g
    n = len(b) // k
    return [
        a.reshape(-1, n, k).sum(2),
        r.reshape(n, k, n, k).sum((1, 3)) / k,
        b.reshape(n, k).sum(1),
        c.reshape(n, k, -1).sum(1) / k,
        d,
    ]


def first_adam(w, grads):
    rate = 0.002 * np.sqrt(1 - 0.999) / (1 - 0.9)
    out = []
    for p, g in zip(w, grads, strict=True):
        g = np.clip(g, -1, 1)
        out.append(p - rate * 0.1 * g / (np.sqrt(0.001 * g * g) + 1e-8))
    return out


def check():
    rng = np.random.default_rng(0)
    seq = lm.train[0].ravel()
    x, y = [seq[j : j + 8 * 32].reshape(8, 32) for j in (0, 4)]

    def prob(w):
        return lm.forward(x, w)[1]

    def err(a, b):
        return float(np.max(np.abs(a - b)))

    def matrix(m, n):
        return rng.normal(0, 1 / np.sqrt(m), (m, n))

    small = [
        matrix(lm.V, 32),
        matrix(32, 32) * 0.7,
        np.zeros(32),
        matrix(32, lm.V),
        np.zeros(lm.V),
    ]
    tied = [w.copy() for w in small]
    print(
        "width,block_entries,pre_prob_error,max_grad_error,post_prob_error,transition_prob_error"
    )
    for width in (32, 128, 256, 512):
        k = 512 // width
        before = prob(tied)
        while len(tied[2]) < width:
            # Same zero-sum perturbations for both implementations.
            seed = int(rng.integers(2**31))
            small = lm.grow(small, np.random.default_rng(seed))
            tied = lm.grow(tied, np.random.default_rng(seed))
        full = expand(tied, k)
        transition = err(before, prob(full))
        pre = err(prob(small), prob(full))
        g = lm.grad(x, y, small)
        gt = pullback(lm.grad(x, y, full), k)
        gradient = max(err(a, b) for a, b in zip(g, gt, strict=True))
        small = first_adam(small, g)
        tied = first_adam(tied, gt)
        post = err(prob(small), prob(expand(tied, k)))
        print(width, k * k, pre, gradient, post, transition, sep=",")
        assert max(pre, gradient, post, transition) < 1e-10


if __name__ == "__main__":
    check()
