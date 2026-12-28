"""Choose pairs to untie at fixed width budgets. Rows are source channels."""

import core
import numpy as np

PROBES = 4
PICKS = 32


def candidates(labels):
    # First 256 representatives never move. Children are appended.
    return np.flatnonzero(np.bincount(labels, minlength=256) == 1)


def noise(seed, round_id, n, dtype):
    """Same perturbation at a given seed/round for every policy and parent ID."""
    rng = np.random.default_rng(9000 + 10 * seed + round_id)
    er = rng.normal(0, 0.03 / np.sqrt(n), (256, n)).astype(dtype)
    ec = rng.normal(0, 0.03 / np.sqrt(n), (256, core.V)).astype(dtype)
    return er, ec


def release(bank, labels, chosen, er, ec):
    """Duplicate input columns, split outgoing rows, append new channels."""
    n = bank.n
    assert n == len(labels)
    assert np.isin(chosen, candidates(labels)).all()
    assert len(np.unique(chosen)) == len(chosen)
    end = n + len(chosen)
    assert end <= bank.capacity
    a, r, b, c, _ = bank.storage
    for w, e in ((r[:, :n], er), (c, ec)):
        half = w[chosen] * 0.5
        w[chosen] = half + e[chosen]
        w[n:end] = half - e[chosen]
    a[:, n:end] = a[:, chosen]
    b[n:end] = b[chosen]
    r[:end, n:end] = r[:end, chosen]
    bank.n = end
    return np.concatenate([labels, chosen])


def contrast(x, y, w, eligible, er, ec):
    """Exact incoming gradient difference for a hypothetical split.

    The sum of sibling adjoints equals the original adjoint. Their difference
    only needs two products with the antisymmetric outgoing perturbations.
    """
    h, p = core.forward(x, w)
    _, r, _, c, _ = w
    p[np.arange(y.size), y.T.ravel()] -= 1
    p /= y.size
    du = core.mm(p, c.T)
    batch = len(x)
    for j in range(len(h) - batch, -1, -batch):
        row = du[j : j + batch]
        row *= 1 - h[j : j + batch] ** 2
        if j:
            du[j - batch : j] += core.mm(row, r.T)
    diff = core.mm(p, ec[eligible].T)
    diff[:-batch] += core.mm(du[batch:], er[eligible].T)
    diff *= 2 * (1 - h[:, eligible] ** 2)
    da = np.zeros((core.V, len(eligible)), dtype=h.dtype)
    np.add.at(da, x.T.ravel(), diff)
    return da, core.mm(h[:-batch].T, diff[batch:]), diff.sum(0)


def rank(w, eligible, er, ec, train, ids):
    # Average signed gradients before taking the norm. When all remaining
    # pairs split, incoming recurrent rows for still-tied sources occur twice.
    n = len(w[2])
    da = np.zeros((core.V, len(eligible)), dtype=float)
    dr = np.zeros((n, len(eligible)), dtype=float)
    db = np.zeros(len(eligible), dtype=float)
    for ix in ids:
        aa, rr, bb = contrast(train[0][ix], train[1][ix], w, eligible, er, ec)
        da += aa
        dr += rr
        db += bb
    squared = (da**2).sum(0) + (dr**2).sum(0) + (dr[eligible] ** 2).sum(0) + db**2
    return np.sqrt(squared) / len(ids)


def choose(bank, labels, mode, seed, round_id, train, ids):
    eligible = candidates(labels)
    er, ec = noise(seed, round_id, bank.n, bank.storage[0].dtype)
    if mode == "random":
        rng = np.random.default_rng(20000 + 10 * seed + round_id)
        chosen = rng.choice(eligible, PICKS, replace=False)
        scores = None
    else:
        scores = rank(bank.params(), eligible, er, ec, train, ids)
        assert mode in ("high", "low") and np.isfinite(scores).all()
        order = np.argsort(scores, kind="stable")
        chosen = eligible[order[-PICKS:] if mode == "high" else order[:PICKS]]
    chosen = np.sort(chosen)
    labels = release(bank, labels, chosen, er, ec)
    return labels, {
        "after_step": 540 + 90 * round_id,
        "eligible": eligible.tolist(),
        "chosen": chosen.tolist(),
        "scores": None if scores is None else scores.tolist(),
    }
