"""Independent dense reference, gradient, partition and growth checks."""

import model as m
import numpy as np
from study import stage_train


def explicit(blocks, shared):
    result = []
    for a, b, c, d, *w in blocks:
        if len(w) == 1:
            r = w[0]
        else:
            r = w[0] @ w[1]
            if shared:
                r = r + np.tile(result[-1][-1], (2, 2)) / 2
        result.append([a, b, c, d, r])
    return result


def reference(blocks, x):
    states = [np.zeros((len(x), len(b))) for _, b, *_ in blocks]
    out = []
    for u in x.T:
        z = 0
        for i, (a, b, c, d, r) in enumerate(blocks):
            v = a[u] + b + states[i] @ r
            if i:
                v += 0.5 * np.tile(states[i - 1], (1, 2))
            states[i] = np.tanh(v)
            z = z + states[i] @ c + d
        p = np.exp(z - z.max(axis=1, keepdims=True))
        out.append(p / p.sum(axis=1, keepdims=True))
    return np.stack(out, axis=1)


def checks():
    rng = np.random.default_rng(42)
    x, y = rng.integers(m.V, size=(2, 3, 5))
    errors = []
    for mode in ("dense", "factor", "shared"):
        blocks = m.init(mode, 7, (6, 12, 24), 6, np.float64)
        shared = mode == "shared"
        for stop in range(1, 4):
            p = reference(explicit(blocks[:stop], shared), x)
            loss = -np.log(np.take_along_axis(p, y[..., None], axis=2)).mean()
            full = m.selection(blocks[:stop])
            value, grad = m.evaluate(blocks, x, y, shared, full, stop)
            np.testing.assert_allclose(loss, value, atol=1e-12, rtol=0)
            for w, g in zip(m.views(blocks, full), grad, strict=True):
                direction = rng.normal(size=w.shape)
                orig = w.copy()
                eps = 1e-6
                w[:] = orig + eps * direction
                plus = m.evaluate(blocks, x, y, shared, stop=stop)[0]
                w[:] = orig - eps * direction
                minus = m.evaluate(blocks, x, y, shared, stop=stop)[0]
                w[:] = orig
                errors.append(abs((plus - minus) / (2 * eps) - (direction * g).sum()))
            if mode == "dense":
                continue
            packed = []
            j = 0
            for block in blocks[:stop]:
                packed.append(grad[j : j + len(block)])
                j += len(block)
            for stage in range(10):
                sel = m.selection(blocks, stage)
                if max(sel) >= stop:
                    continue
                value, partial = m.evaluate(blocks, x, y, shared, sel, stop)
                for a, b in zip(m.views(packed, sel), partial, strict=True):
                    np.testing.assert_allclose(a, b, atol=1e-12, rtol=0)
    print(
        "Dense reference, partial gradients OK. Max finite difference error",
        max(errors),
    )
    assert max(errors) < 1e-8
    blocks = m.init("shared", 0)

    def zeros():
        return [[np.zeros_like(w) for w in b] for b in blocks]

    coverage = zeros()
    sizes = []
    for stage in range(10):
        sel = m.selection(blocks, stage)
        mask = zeros()
        for u, v in zip(m.views(coverage, sel), m.views(mask, sel), strict=True):
            u += 1
            v += 1
        sizes.append(sum(w.size for w in m.views(blocks, sel)))
        for stop in {max(sel) + 1, 3}:
            before = [[w.copy() for w in b] for b in blocks]
            _, state = stage_train(
                blocks, sel, stop, True, (x, y), [np.arange(len(x))], None
            )
            assert sum(a.size + b.size for a, b in state) == 2 * sizes[-1]
            changed = 0
            for block, old, flags in zip(blocks, before, mask, strict=True):
                for w, o, f in zip(block, old, flags, strict=True):
                    assert np.array_equal(w[f == 0], o[f == 0])
                    changed += np.count_nonzero(w != o)
            assert changed > 0
    assert all((w == 1).all() for b in coverage for w in b)
    assert sum(sizes) == m.count(blocks) == 327491
    print("Window coverage, optimizer size and frozen values OK", sizes)
    block = blocks[0]
    for _ in range(2):
        larger = m.grow(block, rng)
        np.testing.assert_allclose(
            reference([block], x), reference([larger], x), atol=1e-6, rtol=0
        )
        block = larger
    print("Growth control preserves predictions")


if __name__ == "__main__":
    checks()
