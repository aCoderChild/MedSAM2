#!/usr/bin/env python3
"""Summarize patient-level and structure-level CAMUS endpoint failures."""

from __future__ import annotations
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--dice-threshold", type=float, default=0.80)
    ap.add_argument("--nsd-threshold", type=float, default=0.50)
    a = ap.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(a.input.open()))
    metrics = [x for x in rows[0] if x.endswith(("_dice", "_nsd"))]
    by_patient = defaultdict(list)
    for r in rows:
        by_patient[r["patient_id"]].append(r)
    patient_rows = []
    for patient, rs in sorted(by_patient.items()):
        out = {"patient_id": patient, "videos": len({r["video"] for r in rs})}
        for m in metrics:
            out[m] = float(np.mean([float(r[m]) for r in rs]))
        patient_rows.append(out)
    with (a.output_dir / "per_patient.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(patient_rows[0]))
        w.writeheader()
        w.writerows(patient_rows)
    fail = []
    for m in metrics:
        threshold = a.dice_threshold if m.endswith("_dice") else a.nsd_threshold
        vals = np.array([float(r[m]) for r in patient_rows])
        fail.append(
            {
                "metric": m,
                "threshold": threshold,
                "patients": len(vals),
                "mean": vals.mean(),
                "median": np.median(vals),
                "iqr": np.percentile(vals, 75) - np.percentile(vals, 25),
                "failure_count": int((vals < threshold).sum()),
                "failure_rate": float((vals < threshold).mean()),
            }
        )
    with (a.output_dir / "failure_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(fail[0]))
        w.writeheader()
        w.writerows(fail)
    # Long table makes it easy to inspect which patient and structure failed.
    long = []
    for r in patient_rows:
        for m in metrics:
            threshold = a.dice_threshold if m.endswith("_dice") else a.nsd_threshold
            if float(r[m]) < threshold:
                long.append(
                    {
                        "patient_id": r["patient_id"],
                        "metric": m,
                        "value": r[m],
                        "threshold": threshold,
                    }
                )
    with (a.output_dir / "failed_patients.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["patient_id", "metric", "value", "threshold"])
        w.writeheader()
        w.writerows(long)
    print(f"patients={len(patient_rows)}")
    for x in fail:
        print(
            f"{x['metric']}: median={x['median']:.4f} IQR={x['iqr']:.4f} failures<{x['threshold']}={x['failure_count']}/{x['patients']}"
        )


if __name__ == "__main__":
    main()
