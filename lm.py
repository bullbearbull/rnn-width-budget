"""Tiny Shakespeare character RNN. Run from workspace with numpy and threadpoolctl."""

import time

import numpy as np

data = np.load("datasets/characters.npz")
T, B = 32, 64
V = len(data["vocab"])


def split(key):
    return tuple(data[j + "_" + key].reshape(-1, T) for j in ("x", "y"))


train, val, test = map(split, ("train", "val", "test"))


def grow(w, rng):
    a, r, b, c, d = w

    def dup(m):
        e = rng.normal(0, 0.03 / np.sqrt(len(m)), m.shape).astype("f")
        return np.stack([m * 0.5 + e, m * 0.5 - e], 1).reshape(-1, m.shape[1])

    return [a.repeat(2, 1), dup(r.repeat(2, 1)), b.repeat(2), dup(c), d]


def forward(x, w):
    a, r, b, c, d = w
    h = np.zeros((T + 1, len(x), len(b)), dtype=a.dtype)
    for i, u in enumerate(a[x.T] + b):
        h[i + 1] = np.tanh(u + h[i] @ r)
    z = h[1:].reshape(-1, len(b)) @ c + d
    p = np.exp(z - z.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    return h, p


def grad(x, y, w):
    h, p = forward(x, w)
    p[np.arange(y.size), y.T.ravel()] -= 1
    p /= y.size
    n = len(w[2])
    dh = (p @ w[3].T).reshape(T, len(x), n)
    g = 0
    for i in reversed(range(T)):
        dh[i] = (dh[i] + g) * (1 - h[i + 1] ** 2)
        g = dh[i] @ w[1].T
    du = dh.reshape(-1, n)
    da = np.zeros_like(w[0])
    np.add.at(da, x.T.ravel(), du)
    return [
        da,
        h[:-1].reshape(-1, n).T @ du,
        du.sum(0),
        h[1:].reshape(-1, n).T @ p,
        p.sum(0),
    ]


def bpc(pair, w, batch=256):
    x, y = pair
    loss = 0
    for i in range(0, len(x), batch):
        _, p = forward(x[i : i + batch], w)
        loss -= np.log2(p[np.arange(len(p)), y[i : i + batch].T.ravel()] + 1e-30).sum(
            dtype=float
        )
    return loss / y.size


def run(
    seed,
    mode,
    checks=16,
    cap=None,
    on_check=None,
    *,
    corpus=None,
    max_width=128,
    eval_batch=256,
    learning_rate=0.003,
    intervals=8,
):
    """Finish whole validation intervals only. cap is in integer matrix FLOPs."""
    if mode not in ("full", "adaptive", "scheduled"):
        raise ValueError(mode)
    training, validation, testing = corpus if corpus is not None else (train, val, test)
    rng = np.random.default_rng(seed)
    order = np.random.default_rng(100 + seed)
    n = max_width if mode == "full" else max_width // 4

    def mat(i, j):
        return rng.normal(0, 1 / np.sqrt(i), (i, j)).astype("f")

    w = [mat(V, n), mat(n, n) * 0.7, np.zeros(n, "f"), mat(n, V), np.zeros(V, "f")]
    hist = []
    rows = []
    train_ops = valid_ops = chars = 0
    start = time.perf_counter()
    stopped = False
    for epoch in range((checks + intervals - 1) // intervals):
        if stopped:
            break
        for ids in np.array_split(order.permutation(len(training[0])), intervals):
            if len(rows) == checks:
                break
            plateau = len(hist) >= 3 and hist[-1] >= 0.95 * hist[-3]
            if n < max_width and (
                (mode == "adaptive" and plateau)
                or (mode == "scheduled" and len(rows) in (5, 10))
            ):
                next_n = 2 * n
            else:
                next_n = n
            extra = (
                2 * training[0][:8].size * (n * (n + V) + next_n * (next_n + V))
                if next_n != n
                else 0
            )
            cost = (6 * len(ids) * T + 2 * validation[0].size) * next_n * (
                next_n + V
            ) + extra
            if cap is not None and train_ops + valid_ops + cost > cap:
                stopped = True
                break
            if next_n != n:
                probe = training[0][:8]
                p = forward(probe, w)[1]
                w = grow(w, rng)
                assert np.max(abs(forward(probe, w)[1] - p)) < 1e-5
                valid_ops += 2 * probe.size * (n * (n + V) + 2 * n * (2 * n + V))
                n *= 2
                hist = []
            if not hist:
                m, v = ([np.zeros_like(t) for t in w] for _ in range(2))
                step = 0
            for j in range(0, len(ids), B):
                ix = ids[j : j + B]
                step += 1
                lr = learning_rate * np.sqrt(1 - 0.999**step) / (1 - 0.9**step)
                grads = grad(training[0][ix], training[1][ix], w)
                for t, u, s, g in zip(w, m, v, grads):
                    np.clip(g, -1, 1, out=g)
                    u *= 0.9
                    u += 0.1 * g
                    s *= 0.999
                    s += 0.001 * g * g
                    t -= lr * u / (np.sqrt(s) + 1e-8)
            hist.append(bpc(validation, w, eval_batch))
            chars += len(ids) * T
            train_ops += 6 * len(ids) * T * n * (n + V)
            valid_ops += 2 * validation[0].size * n * (n + V)
            rows.append(
                [
                    mode,
                    seed,
                    len(rows) + 1,
                    n,
                    chars,
                    train_ops / 1e9,
                    valid_ops / 1e9,
                    time.perf_counter() - start,
                    hist[-1],
                    "",
                ]
            )
            if on_check is not None:
                on_check(rows[-1])
    if not rows:
        raise ValueError("No complete interval fits")
    rows[-1][-1] = bpc(testing, w, eval_batch)
    print([r[3] for r in rows], rows[-1], flush=True)
    return rows
