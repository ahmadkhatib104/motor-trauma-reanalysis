"""Tests of S20 against separate calculations on the version 1 data."""
import csv
import math
import os
import sys
import tempfile
import unittest
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hospital_checks import analyse, contrast, run, tail_count

TABLES = Path(os.environ.get("MOTOR_TABLES", ROOT / "tables"))
S4 = "S4_hospital_periods.csv"
S5 = "S5_missing_by_period.csv"


class HospitalChecks(unittest.TestCase):
    def test_relative_effect_and_log_interval(self):
        rd, rr, _, _ = analyse(TABLES)
        a = (F(15, 181) + F(6, 118) + F(3, 158)) / 3
        b = (F(28, 140) + F(21, 159) + F(9, 131)) / 3
        self.assertAlmostEqual(rd["estimate"], float(100 * (a - b)))
        self.assertAlmostEqual(rr["estimate"], float(a / b))
        self.assertNotAlmostEqual(rr["estimate"], (24 / 457) / (58 / 430))
        # Reference values from a separate patient-level calculation, with
        # the t quantile computed by integration of the Student density.
        self.assertAlmostEqual(rr["se_log_rr_or_pp"], 0.4602078212)
        self.assertAlmostEqual(rr["df"], 3.782900914)
        self.assertAlmostEqual(rr["lower95"], 0.10309868)
        self.assertAlmostEqual(rr["upper95"], 1.40819136)
        self.assertNotIn("permutation_p", rr)

    def test_period_weighting_and_exact_hospital_tail(self):
        rd, _, period, _ = analyse(TABLES)
        self.assertAlmostEqual(period["estimate"], -10.43970894)
        self.assertAlmostEqual(period["lower95"], -27.40303006)
        self.assertAlmostEqual(period["upper95"], 6.52361218)
        for row in (rd, period):
            self.assertEqual((row["tail"], row["assignments"]), (4, 20))
            self.assertEqual(row["permutation_p"], 0.2)

    def test_all_survive_is_descriptive(self):
        rd, _, _, full = analyse(TABLES)
        self.assertAlmostEqual(full["estimate"], -6.75294146)
        self.assertAlmostEqual(full["estimate"] - rd["estimate"], 1.51605968)
        self.assertNotIn("lower95", full)

    def test_ties_and_undefined_ratios(self):
        self.assertEqual(tail_count([F(0)] * 3 + [F(1)] * 3, F(-1)), 2)
        self.assertEqual(tail_count([F(0)] * 6, F(0)), 20)
        with self.assertRaises(ValueError):
            contrast("empty", [F(0)] * 3, [F(1)] * 3, ratio=True)

    def test_reject_invalid_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / S5).write_bytes((TABLES / S5).read_bytes())
            with (TABLES / S4).open(encoding="utf-8-sig", newline="") as f:
                header, *rows = csv.reader(f)
            for field, value in [("hospital_cat", "2"), ("observed", "0"), ("deaths", "500")]:
                broken = [row.copy() for row in rows]
                broken[0][header.index(field)] = value
                if field == "hospital_cat" and broken[0] == rows[0]:
                    broken[0][header.index(field)] = "1"
                self.assert_rejected(folder, header, broken)
            self.assert_rejected(folder, header, rows[:-1])
            self.assert_rejected(folder, header, rows + [rows[0]])

    def assert_rejected(self, folder, header, rows):
        with (folder / S4).open("w", encoding="utf-8", newline="") as f:
            csv.writer(f).writerows([header] + rows)
        with self.assertRaises(ValueError):
            analyse(folder)

    def test_write_new_aggregate_file_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "check.csv"
            run(TABLES, output)
            with output.open(encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 4)
            self.assertTrue(math.isclose(float(rows[1]["estimate"]), 0.38102844554))
            with self.assertRaises(FileExistsError):
                run(TABLES, output)


if __name__ == "__main__":
    unittest.main()
