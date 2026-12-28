"""Logical 512-wide tanh RNN, group representatives in fixed-capacity buffers."""

import numpy as np

V, MAX, T, B = 65, 512, 32, 16
RATE = 0.002
OPS = 0


def mm(x, y):
    global OPS
    OPS += 2 * x.shape[0] * y.size
    return x @ y


class Bank:
    def __init__(self, seed, n, dtype=np.float32, capacity=MAX):
        self.capacity = capacity
        assert n <= capacity
        self.n = n
        self.storage = [
            np.empty(shape, dtype)
            for shape in [
                (V, capacity),
                (capacity, capacity),
                (capacity,),
                (capacity, V),
                (V,),
            ]
        ]
        for w in self.storage:
            w.fill(0)
        self.rng = np.random.default_rng(300 + seed)
        outer = np.random.default_rng(10000 + 10 * seed)
        a, r, _, c, _ = self.params()
        a[:] = outer.normal(0, 1 / np.sqrt(V), a.shape)
        c[:] = outer.normal(0, 1 / np.sqrt(n), c.shape)
        r[:] = np.random.default_rng(seed).normal(0, 0.7 / np.sqrt(n), r.shape)

    def params(self):
        a, r, b, c, d = self.storage
        n = self.n
        return [a[:, :n], r[:n, :n], b[:n], c[:n], d]

    def split(self, target):
        """Populate subgroups in place. Two paired splits take 32 to 128."""
        while self.n < target:
            n = self.n
            assert 2 * n <= target <= self.capacity
            a, r, b, c, _d = self.storage
            # Work backwards so no source is overwritten before it is read.
            for j in range(n - 1, -1, -1):
                a[:, 2 * j : 2 * j + 2] = a[:, j, None].copy()
                b[2 * j : 2 * j + 2] = b[j]
                for w, cols in ((r, 2 * n), (c, V)):
                    src = np.repeat(w[j, :n], 2) if w is r else w[j].copy()
                    e = self.rng.normal(0, 0.03 / np.sqrt(n), cols).astype(w.dtype)
                    w[2 * j, :cols] = src * 0.5 + e
                    w[2 * j + 1, :cols] = src * 0.5 - e
            self.n *= 2
        assert self.n == target


def select(w, start, end):
    a, r, b, c, d = w
    return [a[:, start:end], r[:, start:end], b[start:end], c[start:end]] + (
        [d] if start == 0 else []
    )


def forward(x, w):
    a, r, b, c, d = w
    t, batch = x.shape[1], len(x)
    h = np.empty((t, batch, len(b)), a.dtype)
    for i, ids in enumerate(x.T):
        v = a[ids] + b
        if i:
            v += mm(h[i - 1], r)
        np.tanh(v, out=h[i])
    flat = h.reshape(t * batch, -1)
    z = mm(flat, c) + d
    z -= z.max(1, keepdims=True)
    np.exp(z, out=z)
    z /= z.sum(1, keepdims=True)
    return flat, z


def gradient(x, y, w, start, end):
    """Full temporal adjoints, parameter products for selected channels only."""
    h, p = forward(x, w)
    a, r, _b, c, _d = w
    p[np.arange(y.size), y.T.ravel()] -= 1
    p /= y.size
    du = mm(p, c.T)
    batch = len(x)
    for j in range(len(h) - batch, -1, -batch):
        row = du[j : j + batch]
        row *= 1 - h[j : j + batch] ** 2
        if j:
            du[j - batch : j] += mm(row, r.T)
    sub = du[:, start:end]
    da = np.zeros_like(a[:, start:end])
    np.add.at(da, x.T.ravel(), sub)
    return [da, mm(h[:-batch].T, sub[batch:]), sub.sum(0), mm(h[:, start:end].T, p)] + (
        [p.sum(0)] if start == 0 else []
    )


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


def update(weights, grads, state, step):
    rate = RATE * np.sqrt(1 - 0.999**step) / (1 - 0.9**step)
    for w, g, (a, b) in zip(weights, grads, state, strict=True):
        np.clip(g, -1, 1, out=g)
        a *= 0.9
        a += 0.1 * g
        b *= 0.999
        b += 0.001 * g * g
        w -= rate * a / (np.sqrt(b) + 1e-8)


def gradients(x, y, w, start, end, dense=False):
    n = len(w[2])
    if dense and n < MAX:
        assert (start, end) == (0, n)
        k = MAX // n
        return pullback(gradient(x, y, expand(w, k), 0, MAX), k)
    return gradient(x, y, w, start, end)


def train_window(w, train, ids, start, end, dense, optim):
    active = select(w, start, end)
    if optim is None:
        optim = (0, [(np.zeros_like(u), np.zeros_like(u)) for u in active])
    step, state = optim
    for idx in ids:
        step += 1
        grads = gradients(train[0][idx], train[1][idx], w, start, end, dense)
        update(active, grads, state, step)
        del grads
    return (step, state), sum(u.size for u in active)
