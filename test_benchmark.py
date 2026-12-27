"""Offline consistency checks for the recorded memory and timing experiment."""

import unittest

from summarize_benchmark import inspect_runs, model_bytes, summary


class Benchmark(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.groups = inspect_runs()

    def test_storage(self):
        for h in (32, 64, 128):
            shapes = (65 * h, h * h, h, h * 65, 65)
            self.assertEqual(model_bytes(h), sum(shapes) * 4 * 3)

    def test_paired_workloads(self):
        for mode in ("full", "adaptive"):
            serial = self.groups[f"{mode}-serial"][1]
            parallel = self.groups[f"{mode}-parallel"][1]
            for left, right in zip(serial, parallel, strict=True):
                for a, b in zip(left, right, strict=True):
                    for key in (
                        "chars",
                        "width",
                        "check",
                        "train_GFLOP",
                        "eval_GFLOP",
                        "val_BPC",
                        "test_BPC",
                    ):
                        self.assertEqual(a[key], b[key])

    def test_summary(self):
        costs = summary(self.groups)
        for name, (pairs, runs) in self.groups.items():
            self.assertEqual(len(pairs), 3)
            self.assertEqual(len(runs), 6)
            for run in runs:
                self.assertEqual(
                    [r["width"] for r in run[:6]],
                    [32 if name.startswith("adaptive") else 128] * 6,
                )
                self.assertEqual(run[5]["chars"], 669248)
                self.assertEqual(run[-1]["width"], 128)
            self.assertLessEqual(costs[name]["early_rss"], costs[name]["peak_rss"])
            self.assertLessEqual(costs[name]["rss340"], costs[name]["rss320"])
            self.assertLessEqual(costs[name]["rss320"], costs[name]["peak_rss"])
            self.assertLessEqual(costs[name]["early_pss"], costs[name]["peak_pss"])
            self.assertLess(costs[name]["bpc340"], costs[name]["bpc320"])


if __name__ == "__main__":
    unittest.main()
