"""A fixed stack of RNNs. Row vectors, time-major flattened batches."""

import numpy as np

V = 65
WIDTHS = (128, 256, 512)
RANK = 126
PARTS = (1, 3, 6)
OPS = 0


def mm(x, w):
    global OPS
    OPS += 2 * x.shape[0] * w.size
    return x @ w


def init(arch, seed, widths=WIDTHS, rank=RANK, dtype=np.float32):
    rng = np.random.default_rng(seed)

    def mat(m, n, gain):
        return rng.normal(0, gain / np.sqrt(m), (m, n)).astype(dtype)

    blocks = []
    for i, n in enumerate(widths):
        # Independent streams keep embeddings and readouts paired across stacks.
        outer = np.random.default_rng(10000 + 10 * seed + i)
        a = outer.normal(0, 1 / np.sqrt(V), (V, n)).astype(dtype)
        c = outer.normal(0, 1 / np.sqrt(n), (n, V)).astype(dtype)
        if i == 0 or arch == "dense":
            recurrent = [mat(n, n, 0.7)]
        else:
            recurrent = [mat(n, rank, 1), mat(rank, n, 0.50)]
        blocks.append([a, np.zeros(n, dtype), c, np.zeros(V, dtype), *recurrent])
    return blocks


def grow(block, rng):
    # Dynamic control only. Same perturbation rule as rnn-width-budget/lm.py.
    a, b, c, d, r = block

    def dup(m):
        e = rng.normal(0, 0.03 / np.sqrt(len(m)), m.shape).astype(m.dtype)
        return np.stack([m * 0.5 + e, m * 0.5 - e], 1).reshape(-1, m.shape[1])

    rr = dup(r.repeat(2, 1))
    return [a.repeat(2, 1), b.repeat(2), dup(c), d, rr]


def count(blocks):
    return sum(w.size for b in blocks for w in b)


def pool(x):
    n = x.shape[1] // 2
    return (x[:, :n] + x[:, n:]) * 0.5


def lift(x):
    return np.concatenate((x, x), axis=1)


def rec(blocks, i, x, shared, transpose=False):
    """U(W) = P W P.T / 2 with P = [I; I]. No dense expansion."""
    params = blocks[i][4:]
    if len(params) == 1:
        w = params[0]
        return mm(x, w.T if transpose else w)
    a, b = params
    out = mm(mm(x, b.T), a.T) if transpose else mm(mm(x, a), b)
    if shared:
        out += lift(rec(blocks, i - 1, pool(x), shared, transpose))
    return out


def selection(blocks, stage=None):
    """Return layer -> (channel slice, rank slice). None selects everything."""
    if stage is None:
        return {i: (slice(None), slice(None)) for i in range(len(blocks))}
    for i, parts in enumerate(PARTS):
        if stage < parts:
            block = blocks[i]

            def span(n, stage=stage, parts=parts):
                return slice(n * stage // parts, n * (stage + 1) // parts)

            return {i: (span(len(block[1])), span(block[4].shape[1]))}
        stage -= parts
    raise ValueError("Stage outside sweep")


def views(blocks, sel):
    for i, (s, k) in sel.items():
        a, b, c, d, *w = blocks[i]
        yield from (a[:, s], b[s], c[s])
        if not s.start:
            yield d
        if len(w) == 1:
            yield w[0]
        else:
            yield from (w[0][:, k], w[1][k])


def grad_rec(blocks, i, h, du, shared, sel, grads):
    """A shared parameter receives contributions from all of its uses."""
    if i in sel:
        _, k = sel[i]
        params = blocks[i][4:]
        if len(params) == 1:
            grads[i][-1] += mm(h.T, du)
        else:
            a, b = params
            grads[i][-2] += mm(h.T, mm(du, b[k].T))
            grads[i][-1] += mm(mm(h, a[:, k]).T, du)
    if shared and i > min(sel):
        # Forward output is duplicated, so its adjoint is the sum.
        grad_rec(blocks, i - 1, pool(h), 2 * pool(du), shared, sel, grads)


def evaluate(blocks, x, y, shared, sel=None, stop=None):
    """Prefix loss and exact BPTT for selected tensors. None means inference."""
    stop = len(blocks) if stop is None else stop
    n, t = x.shape
    ids = x.T.ravel()
    target = y.T.ravel()
    rows = np.arange(x.size)
    tape = []
    prev = None
    logits = 0
    for i, (a, b, c, d, *_) in enumerate(blocks[:stop]):
        h = a[ids] + b
        if i:
            h += 0.5 * lift(prev)
        for j in range(0, n * t, n):
            v = h[j : j + n]
            if j:
                v += rec(blocks, i, h[j - n : j], shared)
            np.tanh(v, out=v)
        logits = logits + mm(h, c) + d
        if sel and i >= min(sel):
            tape.append(h)
        prev = h
    logits -= logits.max(axis=1, keepdims=True)
    np.exp(logits, out=logits)
    logits /= logits.sum(axis=1, keepdims=True)
    loss = -np.log(logits[rows, target].astype(float)).mean()
    if not sel:
        return loss, []
    assert 0 <= min(sel) <= max(sel) < stop
    logits[rows, target] -= 1
    logits /= x.size
    grads = {
        i: [
            np.zeros_like(w)
            for w in list(views(blocks, {i: sel[i]}))[-(len(blocks[i]) - 4) :]
        ]
        for i in sel
    }
    upstream = 0
    for i in reversed(range(min(sel), stop)):
        h = tape.pop()
        du = mm(logits, blocks[i][2].T)
        du += upstream
        for j in range(n * (t - 1), -1, -n):
            row = du[j : j + n]
            row *= 1 - h[j : j + n] ** 2
            if j:
                du[j - n : j] += rec(blocks, i, row, shared, True)
        if i in sel:
            s, _ = sel[i]
            a = np.zeros_like(blocks[i][0][:, s])
            np.add.at(a, ids, du[:, s])
            gs = [a, du[:, s].sum(0), mm(h[:, s].T, logits)]
            if not s.start:
                gs.append(logits.sum(0))
            grads[i] = gs + grads[i]
        grad_rec(blocks, i, h[:-n], du[n:], shared, sel, grads)
        if i > min(sel):
            upstream = pool(du)
    return loss, [g for i in sel for g in grads[i]]
