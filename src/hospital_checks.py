"""Exploratory S20: use the six intact hospitals in aggregate tables S4 and S5."""

import argparse
import csv
import math
from fractions import Fraction
from itertools import combinations, product
from pathlib import Path
from statistics import mean, variance

from scipy.stats import t


def read_cells(path, columns):
    cells = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            key = int(row["hospital"]), int(row["study_period"])
            if key in cells:
                raise ValueError(f"Duplicate hospital-period: {key}")
            cells[key] = tuple(int(row[c]) for c in ["hospital_cat", *columns])
    if set(cells) != set(product(range(1, 7), range(1, 13))):
        raise ValueError("Expected hospitals 1-6 and periods 1-12")
    return cells


def summaries(tables):
    counts = read_cells(tables / "S4_hospital_periods.csv", ["observed", "deaths"])
    losses = read_cells(tables / "S5_missing_by_period.csv", ["n", "lost"])
    by_site = {}
    for h in range(1, 7):
        arms, risks = set(), []
        total = known = deaths = 0
        for period in range(1, 13):
            arm, k, d = counts[h, period]
            arm5, n, missing = losses[h, period]
            arms.update((arm, arm5))
            if k <= 0 or not 0 <= d <= k or missing < 0 or k + missing != n:
                raise ValueError(f"Inconsistent counts for hospital {h}, period {period}")
            risks.append(Fraction(d, k))
            total += n
            known += k
            deaths += d
        if len(arms) != 1 or not arms <= {1, 2}:
            raise ValueError(f"Inconsistent allocation for hospital {h}")
        by_site[h] = (arms.pop(), Fraction(deaths, known), mean(risks), Fraction(deaths, total))
    if sum(row[0] == 1 for row in by_site.values()) != 3:
        raise ValueError("Expected three hospitals per arm")
    return by_site


def tail_count(risks, difference):
    # All inputs are rational; the comparison includes exact ties.
    return sum(
        abs((2 * sum(subset) - sum(risks)) / 3) >= abs(difference)
        for subset in combinations(risks, 3)
    )


def contrast(label, trained, controls, ratio=False, descriptive=False):
    a, b = mean(trained), mean(controls)
    if ratio and min(a, b) <= 0:
        raise ValueError("Log risk ratio requires two positive arm means")
    effect = a / b if ratio else 100 * (a - b)
    result = dict(analysis=label, scale="risk_ratio" if ratio else "difference_pp",
                  trained_pct=float(100 * a), control_pct=float(100 * b), estimate=float(effect))
    if descriptive:
        return result
    # Delta method applied to log(arithmetic mean), not mean(log risk).
    u, v = variance(trained) / 3, variance(controls) / 3
    if ratio:
        u, v = u / a**2, v / b**2
    if not (u + v):
        raise ValueError("No between-hospital variation for an interval")
    df = float(2 * (u + v)**2 / (u**2 + v**2))
    se = math.sqrt(u + v) * (1 if ratio else 100)
    half = float(t.ppf(0.975, df)) * se
    if ratio:
        low, high = float(effect) * math.exp(-half), float(effect) * math.exp(half)
    else:
        low, high = float(effect) - half, float(effect) + half
        tail = tail_count(trained + controls, a - b)
        result.update(tail=tail, assignments=20, permutation_p=tail / 20)
    result.update(se_log_rr_or_pp=se, df=df, lower95=low, upper95=high)
    return result


def analyse(tables):
    sites = summaries(tables)

    def split(column):
        return tuple([row[column] for row in sites.values() if row[0] == arm] for arm in (1, 2))

    return [
        contrast("known_status", *split(1)),
        contrast("known_status", *split(1), ratio=True),
        contrast("equal_periods", *split(2)),
        contrast("all_missing_survive", *split(3), descriptive=True),
    ]


def run(tables, output):
    rows = analyse(tables)
    fields = ["analysis", "scale", "trained_pct", "control_pct", "estimate",
              "se_log_rr_or_pp", "df", "lower95", "upper95", "tail", "assignments", "permutation_p"]
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tables", type=Path, help="Directory containing S4 and S5")
    parser.add_argument("output", type=Path, help="New CSV to create (will not overwrite)")
    args = parser.parse_args()
    run(args.tables, args.output)
