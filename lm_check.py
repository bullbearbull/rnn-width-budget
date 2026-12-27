import numpy as np
from threadpoolctl import threadpool_limits

from lm import V, forward, grad, grow, train

with threadpool_limits(1):
    rng = np.random.default_rng(31)
    x, y = [a[:4] for a in train]
    w = [rng.normal(0, 0.1, s) for s in [(V, 8), (8, 8), (8,), (8, V), (V,)]]

    def loss():
        p = forward(x, w)[1]
        return -np.log(p[np.arange(y.size), y.T.ravel()]).mean()

    for param, g in zip(w, grad(x, y, w)):
        direction = rng.normal(size=param.shape)
        eps = 1e-5
        param += eps * direction
        plus = loss()
        param -= 2 * eps * direction
        minus = loss()
        param += eps * direction
        np.testing.assert_allclose(
            (plus - minus) / (2 * eps), np.sum(g * direction), atol=1e-7
        )
    np.testing.assert_allclose(forward(x, w)[1], forward(x, grow(w, rng))[1], atol=1e-6)
    print("Gradient and growth checks passed")
