"""Regression tests for checked-in records. No training or network required."""

import csv
import unittest
from pathlib import Path

from analyze import MODES, compare, load, read
from chart import chart, goals


class Records(unittest.TestCase):
    def test_replay(self):
        original, ref_cap = load(Path("results/original"))
        replay, cap = load(Path("results/replay"))
        self.assertEqual(len(cap), 9)
        compare(original, replay)
        compare(ref_cap, {k: cap[k] for k in ref_cap})
        for name in ("lm", "budget", "pretrained"):

            def records(folder, name=name):
                with Path(f"results/{folder}/{name}.csv").open() as f:
                    return [
                        {k: v for k, v in row.items() if k != "seconds"}
                        for row in csv.DictReader(f)
                    ]

            self.assertEqual(records("original"), records("replay"))

    def test_extra_seeds(self):
        self.assertEqual(
            set(read(Path("results/replay/extra.csv"))),
            {(mode, seed) for mode in MODES for seed in range(3, 6)},
        )

    def test_targets(self):
        rows = list(goals())
        self.assertEqual(len(rows), 6)
        self.assertEqual([round(x, 1) for x in rows[0][-1]], [67.4, 15.1])
        self.assertEqual([round(x, 1) for x in rows[1][-1]], [31.8, -10.8])
        for lang, filename in (("en", "targets.svg"), ("ko", "targets.ko.svg")):
            with self.subTest(lang=lang):
                self.assertEqual(
                    chart(lang), (Path("figures") / filename).read_text(encoding="utf8")
                )


if __name__ == "__main__":
    unittest.main()
