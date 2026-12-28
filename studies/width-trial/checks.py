"""Check branch selection and rollback against distinct, independent model copies."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import copy
from unittest.mock import patch

import core
import numpy as np
import study


def compare(bank, opt, ref, ref_opt):
    assert bank.n == ref.n and opt[0] == ref_opt[0]
    assert bank.rng.bit_generator.state == ref.rng.bit_generator.state
    for a, b in zip(bank.params(), ref.params(), strict=True):
        np.testing.assert_array_equal(a, b)
    for (a, b), (x, y) in zip(opt[1], ref_opt[1], strict=True):
        np.testing.assert_array_equal(a, x)
        np.testing.assert_array_equal(b, y)


def check():
    assert not study.stagnant([4.5])
    assert study.stagnant([4.5, 4.51])
    assert study.stagnant([4.5, 4.495])
    assert not study.stagnant([4.5, 4.48])
    assert not study.prefer_split(4.5, 4.496)
    assert study.prefer_split(4.5, 4.494)
    assert not study.prefer_split(4.5, np.nan)
    rng = np.random.default_rng(912)
    train = tuple(rng.integers(core.V, size=(2, 24, 12)))
    val = tuple(rng.integers(core.V, size=(2, 12, 12)))
    ids = rng.permutation(24).reshape(4, 6)
    for width in (32, 128, 256):
        for take in (False, True):
            bank = core.Bank(7, width)
            ptrs = [w.ctypes.data for w in bank.storage]
            opt, _ = core.train_window(
                bank.params(), train, ids[:1], 0, width, False, None
            )
            control = copy.deepcopy(bank)
            split = copy.deepcopy(bank)
            opt_keep, keep = study.execute(
                control, copy.deepcopy(opt), width, train, ids[1:3], val
            )
            opt_grow, grow = study.execute(
                split, None, study.larger(width), train, ids[1:3], val
            )
            core.OPS = 0
            with patch.object(study, "prefer_split", return_value=take):
                opt, winner, loser = study.trial(bank, opt, train, ids[1:3], val)
            assert core.OPS == keep["ops"] + grow["ops"]
            assert winner["bpc"] == (grow if take else keep)["bpc"]
            assert loser["bpc"] == (keep if take else grow)["bpc"]
            ref, ref_opt = (split, opt_grow) if take else (control, opt_keep)
            compare(bank, opt, ref, ref_opt)
            assert [w.ctypes.data for w in bank.storage] == ptrs
            # Test the next update and verify that unused slots cannot affect a later split.
            opt, _ = study.execute(bank, opt, bank.n, train, ids[3:], val)
            ref_opt, _ = study.execute(ref, ref_opt, ref.n, train, ids[3:], val)
            compare(bank, opt, ref, ref_opt)
            if not take:
                bank.split(study.larger(width))
                ref.split(study.larger(width))
                for a, b in zip(bank.params(), ref.params(), strict=True):
                    np.testing.assert_array_equal(a, b)
    print(
        "Passed both decisions at 32, 128 and 256. Active weights, Adam, RNG, next updates and later splits match independent copies."
    )


if __name__ == "__main__":
    check()
