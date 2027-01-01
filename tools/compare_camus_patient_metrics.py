#!/usr/bin/env python3
"""Paired patient-level comparison of two evaluator CSV files."""

import argparse
import csv
from collections import defaultdict
import numpy as np


def patient_means(path):
    rows = list(csv.DictReader(open(path)))
    out = defaultdict(lambda: defaultdict(list))
    for r in rows:
        for k, v in r.items():
            if k.endswith(("_dice", "_nsd")):
                out[r["patient_id"]][k].append(float(v))
    return {p: {k: float(np.mean(v)) for k, v in d.items()} for p, d in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--output", default="paired_results.csv")
    x = ap.parse_args()
    a, b = patient_means(x.a), patient_means(x.b)
    patients = sorted(set(a) & set(b))
    metrics = sorted(next(iter(a.values())))
    rng = np.random.default_rng(0)
    rows = []
    for m in metrics:
        d = np.array([b[p][m] - a[p][m] for p in patients])
        boots = np.array(
            [np.mean(rng.choice(d, len(d), replace=True)) for _ in range(10000)]
        )
        rows.append(
            {
                "metric": m,
                "patients": len(d),
                "mean_difference_b_minus_a": d.mean(),
                "median_difference": np.median(d),
                "sd_difference": d.std(ddof=1),
                "ci95_low": np.percentile(boots, 2.5),
                "ci95_high": np.percentile(boots, 97.5),
            }
        )
    with open(x.output, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
