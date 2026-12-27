"""Check the larger experiment without retraining or downloading the corpus."""

import unittest

from scale import BLOCKS, CASES, STEPS, shift
from summarize_scale import load, memory, metrics, pairs, summarize


class Scaling(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load()
        cls.stats = summarize(cls.data)

    def test_matched_inputs(self):
        for seed in range(3):
            grow, small = [
                self.data[f"{name}-{seed}"]["runs"][0] for name in ("grow", "small")
            ]
            for a, b in zip(grow, small):
                if a["width"] != 128:
                    break
                self.assertEqual(a["val_BPC"], b["val_BPC"])
            self.assertEqual(
                {self.stats[name]["matched"]["chars"] for name in CASES},
                {STEPS * BLOCKS * 32},
            )
            self.assertEqual(
                {self.stats[name]["baseline"] for name in ("small", "wide", "grow")},
                {self.stats["wide"]["baseline"]},
            )

    def test_memory(self):
        samples = [(0, 99), (2, 40), (4, 60), (8, 80), (11, 99)]
        result = memory(samples, 1, 10)
        # Midpoints at 3 s and 6 s give durations of 2, 3 and 4 s.
        self.assertEqual(result["mib_s"], 2 * 40 + 3 * 60 + 4 * 80)
        self.assertEqual(result["peak_pss"], 80)
        self.assertAlmostEqual(result["avg_pss"], result["mib_s"] / 9)
        for session in self.data.values():
            if len(session["runs"]) == 1:
                costs = metrics(session)
                self.assertLessEqual(costs["avg_pss"], costs["peak_pss"])
                self.assertLessEqual(costs["peak_pss"], costs["peak_rss"] + 1)
        for name in ("wide", "grow"):
            self.assertGreater(pairs(self.data, name)["peak_pss"], 0)

    def test_horizons(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("NumPy needed for synthetic data layout")
        source = np.arange(128)
        x1, y1 = shift((source,), 1)
        x4, y4 = shift((source,), 4)
        np.testing.assert_array_equal(x1, x4)
        np.testing.assert_array_equal(x1 + 1, y1)
        np.testing.assert_array_equal(x4 + 4, y4)
        self.assertLess(y4.max(), len(source))
        self.assertEqual(y4.shape, (3, 32))


if __name__ == "__main__":
    unittest.main()
