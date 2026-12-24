"""Regression and independent enumeration checks for the exploratory supplement."""
import csv
import itertools
import math
import os
import sys
import tempfile
import unittest
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from extend_motor import run

DATA = Path(os.environ.get("MOTOR_DTA", ROOT / "data/raw/motor/Appendix 13 MOTOR TRIAL DATASET.dta"))

# Aggregate counts, ordered H1-H6: enrolled, deaths, unknown outcomes.
TRAINED = ((189, 15, 8), (140, 6, 22), (172, 3, 14))
CONTROL = ((166, 28, 26), (183, 21, 24), (153, 9, 22))


def enumerate_means(arm):
    """Enumerate site-level completions rather than using ordered increments."""
    scores = defaultdict(list)
    for extra in itertools.product(*(range(m + 1) for _, _, m in arm)):
        score = sum(Fraction(d + x, n) for (n, d, _), x in zip(arm, extra)) / 3
        scores[sum(extra)].append(score)
    return {k: (min(values), max(values)) for k, values in scores.items()}


class RevisionChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.folder = Path(cls.temp.name) / "extension"
        run(DATA, cls.folder)
        cls.training = enumerate_means(TRAINED)
        cls.control = enumerate_means(CONTROL)

    def rows(self, table_id, size):
        paths = list(self.folder.glob(f"S{table_id}_*.csv"))
        self.assertEqual(len(paths), 1)
        with paths[0].open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), size)
        return rows

    def test_all_extremes(self):
        seen = set()
        for row in self.rows(15, 45 * 73):
            i, j = int(row["training_deaths"]), int(row["control_deaths"])
            seen.add((i, j))
            low, high = self.training[i]
            a, b = self.control[j]
            self.assertAlmostEqual(float(row["minimum_pp"]), float(100 * (low - b)), 10)
            self.assertAlmostEqual(float(row["maximum_pp"]), float(100 * (high - a)), 10)
        self.assertEqual(len(seen), 45 * 73)

    def test_thresholds(self):
        seen = set()
        for row in self.rows(14, 73 * 3):
            j = int(row["control_deaths"])
            goal = int(row["target_pp"])
            self.assertIn(goal, (-5, -2, 0))
            seen.add((j, goal))
            lo, hi = self.control[j]

            def first(values):
                return next((str(i) for i, value in enumerate(values)
                             if 100 * value >= goal), "")

            self.assertEqual(row["first_possible"],
                             first(self.training[i][1] - lo for i in range(45)))
            self.assertEqual(row["first_guaranteed"],
                             first(self.training[i][0] - hi for i in range(45)))
            self.assertEqual(row["pooled_threshold"],
                             first(Fraction(24 + i, 501) - Fraction(58 + j, 502)
                                   for i in range(45)))
        self.assertEqual(len(seen), 73 * 3)

    def test_allocation_pairs(self):
        rows = self.rows(16, 20)
        lookup = {frozenset(r["training_sites"].split("/")): r for r in rows}
        self.assertEqual(len(lookup), 20)
        for sites, row in lookup.items():
            self.assertEqual(len(sites), 3)
            reverse = lookup[frozenset("123456") - sites]
            for col in ("equal_pp", "pooled_pp"):
                self.assertAlmostEqual(float(row[col]), -float(reverse[col]), 11)
        obs = lookup[frozenset("123")]
        self.assertAlmostEqual(float(obs["equal_pp"]), -8.2690011399461)
        self.assertAlmostEqual(float(obs["pooled_pp"]), 100 * (24 / 457 - 58 / 430))
        for col in ("equal_tail", "pooled_tail"):
            self.assertEqual(sum(int(r[col]) for r in rows), 4)

    def test_coding_and_follow_up(self):
        expected = {
            "all": (1003, 887, 82, -8.27),
            "age": (1002, 886, 82, -8.25),
            "either_flag": (997, 886, 81, -8.08),
            "age_and_either_flag": (996, 885, 81, -8.06),
            "head_flag": (949, 883, 78, -7.88),
        }
        for r in self.rows(17, 5):
            counts = tuple(int(r[k]) for k in ("enrolled", "known", "deaths"))
            self.assertEqual(counts + (round(float(r["equal_pp"]), 2),),
                             expected.pop(r["restriction"]))
        rows = self.rows(18, 4)
        subset = [r for r in rows if r["head_flag"] == "0"]
        for key, value in (("enrolled", 54), ("survived", 0), ("died", 4),
                           ("lost", 50), ("missing_gcs", 54)):
            self.assertEqual(sum(int(r[key]) for r in subset), value)

    def test_reference_diagnostics(self):
        values = {r["diagnostic"]: float(r["value"]) for r in self.rows(19, 6)}
        common = 82 / 887
        score = (24 / 457 - 58 / 430) / math.sqrt(
            common * (1 - common) * (1 / 457 + 1 / 430))
        self.assertAlmostEqual(values["Pearson_chisq_1df"], score ** 2, 10)
        self.assertAlmostEqual(values["printed_ratio_t4_P"], 0.0161300899, 9)
        self.assertAlmostEqual(values["printed_ratio_normal_P"], 0.0000633425, 9)

    def test_input_and_output_guards(self):
        with self.assertRaises(FileExistsError):
            run(DATA, self.folder)
        with self.assertRaises(ValueError):
            run(Path(__file__), self.folder / "unexpected")
        self.assertEqual(len(list(self.folder.iterdir())), 6)


if __name__ == "__main__":
    unittest.main()
