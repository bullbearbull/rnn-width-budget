"""Verify the compact score by actually instantiating all 512 channels."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import copy
import tempfile
from pathlib import Path

import core
import numpy as np
import policy
import study


def check():
    rng = np.random.default_rng(10)
    pair = rng.integers(core.V, size=(2, 12, 9))
    ids = np.arange(12).reshape(3, 4)
    bank = core.Bank(30, 32, np.float64)
    ptrs = [w.ctypes.data for w in bank.storage]
    bank.split(256)
    labels = np.arange(256)
    for rd in range(2):
        w = bank.params()
        n = bank.n
        opt, _ = core.train_window(w, pair, ids, 0, n, False, None)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ckpt.npz"
            study.save_state(path, bank, opt)
            restore = core.Bank(0, n, np.float64)
            opt2 = study.restore(path, restore, True)
            ref = copy.deepcopy(bank)
            core.train_window(ref.params(), pair, ids, 0, n, False, copy.deepcopy(opt))
            core.train_window(restore.params(), pair, ids, 0, n, False, opt2)
            for a, b in zip(ref.params(), restore.params(), strict=True):
                np.testing.assert_array_equal(a, b)
        eligible = policy.candidates(labels)
        er, ec = policy.noise(30, rd, n, np.float64)
        fast = policy.rank(w, eligible, er, ec, pair, ids)
        assert (
            np.count_nonzero(policy.rank(w, eligible, er * 0, ec * 0, pair, ids)) == 0
        )
        ref = copy.deepcopy(bank)
        policy.release(ref, labels, eligible, er, ec)
        assert ref.n == 512
        grads = np.stack(
            [
                np.concatenate([a, r, b[None, :]], axis=0)
                for ix in ids
                for a, r, b, _, _ in [
                    core.gradient(pair[0][ix], pair[1][ix], ref.params(), 0, 512)
                ]
            ]
        ).mean(0)
        direct = np.linalg.norm(grads[:, eligible] - grads[:, n:], axis=0)
        np.testing.assert_allclose(fast, direct, atol=1e-12, rtol=1e-10)
        assert np.array_equal(np.argsort(fast), np.argsort(direct))
        before = core.forward(pair[0], w)[1]
        np.testing.assert_allclose(
            before, core.forward(pair[0], ref.params())[1], atol=1e-12, rtol=0
        )
        for mode in ("random", "low", "high"):
            trial = copy.deepcopy(bank)
            _, event = policy.choose(trial, labels, mode, 30, rd, pair, ids)
            if mode != "random":
                selected = (
                    np.argsort(direct)[-32:]
                    if mode == "high"
                    else np.argsort(direct)[:32]
                )
                assert set(event["chosen"]) == set(eligible[selected])
            np.testing.assert_allclose(
                before, core.forward(pair[0], trial.params())[1], atol=1e-12, rtol=0
            )
        labels, _ = policy.choose(bank, labels, "high", 30, rd, pair, ids)
        assert ptrs == [w.ctypes.data for w in bank.storage]
        assert bank.n == n + 32
        print(
            f"width {n}, maximum score error {np.max(abs(fast - direct)):.2g}, all rankings identical"
        )
    assert len(policy.candidates(labels)) == 192
    print(
        "Passed split continuity, symmetry, gradient ranking, buffer and optimizer restore checks"
    )


if __name__ == "__main__":
    check()
