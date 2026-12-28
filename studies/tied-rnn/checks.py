"""Fast numerical checks, synthetic data only."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import core
import numpy as np


def check():
    rng = np.random.default_rng(2026)
    x, y = rng.integers(core.V, size=(2, 4, 12))
    bank = core.Bank(0, 32, np.float64)
    ref = core.Bank(0, 32, np.float64)
    addresses = [a.ctypes.data for a in bank.storage]
    maxerr = 0.0

    def compare(a, b):
        nonlocal maxerr
        maxerr = max(maxerr, float(np.max(abs(a - b))))
        np.testing.assert_allclose(a, b, atol=1e-10, rtol=0)

    for n in (32, 128, 256, 512):
        before = core.forward(x, bank.params())[1]
        bank.split(n)
        ref.split(n)
        assert addresses == [a.ctypes.data for a in bank.storage]
        w = bank.params()
        compare(before, core.forward(x, w)[1])
        # Compare to actual expansion of the 512 neurons after each update.
        opt = optref = None
        for i in range(3):
            big = core.expand(ref.params(), 512 // n)
            h, p = core.forward(x, w)
            hd, pd = core.forward(x, big)
            compare(h.repeat(512 // n, 1), hd)
            compare(p, pd)
            for g, r in zip(
                core.gradient(x, y, w, 0, n),
                core.gradients(x, y, ref.params(), 0, n, True),
                strict=True,
            ):
                compare(g, r)
            opt, _ = core.train_window(w, (x, y), [np.arange(len(x))], 0, n, False, opt)
            optref, _ = core.train_window(
                ref.params(), (x, y), [np.arange(len(x))], 0, n, True, optref
            )
        compare(core.forward(x, w)[1], core.forward(x, ref.params())[1])
    print(
        "Fixed buffers, splits, dense vs compact gradients and Adam OK. Max error",
        maxerr,
    )
    # Validate derivatives separately with directional differences.
    small = core.Bank(5, 32, np.float64).params()
    grad = core.gradient(x, y, small, 0, 32)

    def loss():
        probs = core.forward(x, small)[1]
        return -np.log(probs[np.arange(x.size), y.T.ravel()]).mean()

    for a, g in zip(small, grad, strict=True):
        direction = rng.normal(size=a.shape)
        prev = a.copy()
        eps = 1e-6
        a[:] = prev + eps * direction
        plus = loss()
        a[:] = prev - eps * direction
        minus = loss()
        a[:] = prev
        np.testing.assert_allclose(
            (plus - minus) / (2 * eps), np.sum(direction * g), atol=2e-9, rtol=0
        )
    print("Directional derivatives OK")
    for n, pieces in ((256, 2), (512, 10)):
        bank = core.Bank(42, n)
        w = bank.params()
        coverage = [np.zeros_like(u) for u in w]
        for j in range(pieces):
            start = n * j // pieces
            end = n * (j + 1) // pieces
            g = core.gradient(x, y, w, start, end)
            full = core.select(core.gradient(x, y, w, 0, n), start, end)
            for a, b in zip(g, full, strict=True):
                np.testing.assert_allclose(a, b, atol=1e-6, rtol=1e-5)
            mask = [np.zeros_like(u) for u in w]
            for a, b in zip(
                core.select(coverage, start, end),
                core.select(mask, start, end),
                strict=True,
            ):
                a += 1
                b += 1
            prev = [u.copy() for u in w]
            (_, state), active = core.train_window(
                w, (x, y), [np.arange(len(x))], start, end, False, None
            )
            assert sum(u.size + v.size for u, v in state) == active * 2
            for a, b, m in zip(w, prev, mask, strict=True):
                assert np.array_equal(a[m == 0], b[m == 0])
                if m.any():
                    assert np.any(a[m == 1] != b[m == 1])
        assert all(np.all(m == 1) for m in coverage)
    print("Window coverage, frozen values, optimizer sizes and gradient slices OK")


if __name__ == "__main__":
    check()
