#!/usr/bin/env python3
"""Aggregate Phase I.5 frame metrics into patient-level tables and report."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np


def read_csv(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def write(p, rows):
    if not rows:
        return
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--bootstrap", type=int, default=10000)
    a = ap.parse_args()
    root = a.root
    rows = read_csv(root / "frame_metrics.csv")
    idcols = {"config", "seed", "patient_id", "view", "phase"}
    metric = [k for k in rows[0] if k not in idcols]
    groups = defaultdict(list)
    for r in rows:
        for m in metric:
            v = float(r[m])
            if np.isfinite(v):
                groups[(r["config"], r["seed"], r["patient_id"], m)].append(v)
    seed_patient = []
    for (c, s, p, m), v in groups.items():
        seed_patient.append(
            {
                "config": c,
                "seed": s,
                "patient_id": p,
                "metric": m,
                "value": float(np.mean(v)),
            }
        )
    # Average the three independent seeds within each patient before reporting
    # patient-level uncertainty. This keeps the bootstrap unit at 50 patients.
    patient = []
    by_patient = defaultdict(list)
    for r in seed_patient:
        by_patient[(r["config"], r["patient_id"], r["metric"])].append(r["value"])
    for (c, p, m), v in by_patient.items():
        patient.append(
            {"config": c, "patient_id": p, "metric": m, "value": float(np.mean(v))}
        )
    write(root / "patient_metrics.csv", patient)
    summary = []
    by = defaultdict(list)
    for r in patient:
        by[(r["config"], r["metric"])].append(r["value"])
    for (c, m), v in by.items():
        summary.append(
            {
                "config": c,
                "metric": m,
                "n_patients": len(v),
                "mean": np.mean(v),
                "median": np.median(v),
                "sd": np.std(v, ddof=1) if len(v) > 1 else 0,
                "iqr": np.percentile(v, 75) - np.percentile(v, 25),
            }
        )
    write(root / "patient_metric_summary.csv", summary)
    table = {(r["config"], r["patient_id"], r["metric"]): r["value"] for r in patient}
    configs = sorted({r["config"] for r in patient})
    out = []
    rng = np.random.default_rng(20261230)
    for m in metric:
        for i, c1 in enumerate(configs):
            for c2 in configs[i + 1 :]:
                d = np.array(
                    [
                        table[(c2, p, m)] - table[(c1, p, m)]
                        for p in sorted({x[1] for x in table if x[2] == m})
                        if (c1, p, m) in table and (c2, p, m) in table
                    ],
                    float,
                )
                if len(d) == 0:
                    continue
                boot = rng.choice(d, (a.bootstrap, len(d)), replace=True).mean(1)
                out.append(
                    {
                        "metric": m,
                        "config_a": c1,
                        "config_b": c2,
                        "n_patients": len(d),
                        "mean_difference_b_minus_a": d.mean(),
                        "ci95_low": np.percentile(boot, 2.5),
                        "ci95_high": np.percentile(boot, 97.5),
                    }
                )
    write(root / "paired_patient_bootstrap.csv", out)
    md = (
        json.loads((root / "run_metadata.json").read_text())
        if (root / "run_metadata.json").exists()
        else {}
    )
    primary = [
        r
        for r in summary
        if r["metric"] in ("lv_cavity_dice", "myocardium_dice", "left_atrium_dice")
    ]
    with open(root / "COMPLEMENTARITY_REPORT.md", "w") as f:
        f.write("# Phase I.5 Multiscale Complementarity\n\n")
        f.write(
            "This report is generated from the frozen MedSAM2 Latest feature experiment. The held-out test split is not used.\n\n"
        )
        f.write(
            f"Checkpoint SHA256: `{md.get('checkpoint_sha256', 'unknown')}`. Patient metrics are averaged within patient before bootstrap resampling. Bootstrap resamples: {a.bootstrap}.\n\n"
        )
        f.write(
            "## Primary foreground results\n\n| Config | Metric | Mean | Median | IQR | N |\n|---|---|---:|---:|---:|---:|\n"
        )
        for r in primary:
            f.write(
                f"| {r['config']} | {r['metric']} | {r['mean']:.4f} | {r['median']:.4f} | {r['iqr']:.4f} | {int(r['n_patients'])} |\n"
            )
        f.write(
            "\n## Interpretation and limitations\n\nAll heads are single 1x1 convolutions trained independently on frozen pooled FPN features. FPN features were extracted once and PCA transformations were fitted using training patients only. The B1 control reuses A3 exactly. Metrics describe feature accessibility under this probe and do not establish how native MedSAM2 uses the representations.\n"
        )


if __name__ == "__main__":
    main()
