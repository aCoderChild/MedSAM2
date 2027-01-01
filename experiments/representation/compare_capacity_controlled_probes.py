#!/usr/bin/env python3
"""Final Phase I.5 comparisons using seed-averaged patient units."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--resamples", type=int, default=10000)
    a = ap.parse_args()
    f = pd.read_csv(a.root / "frame_metrics.csv")
    structures = ["lv_cavity_dice", "myocardium_dice", "left_atrium_dice"]
    f["foreground_macro_dice"] = f[structures].mean(axis=1)
    # Frame -> patient within seed -> patient mean across seeds.
    x = f.groupby(["config", "seed", "patient_id"], as_index=False)[
        [
            "foreground_macro_dice",
            "lv_cavity_dice",
            "myocardium_dice",
            "left_atrium_dice",
            "lv_epi_dice",
            "hard_background_fpr",
        ]
    ].mean()
    p = x.groupby(["config", "patient_id"], as_index=False).mean(numeric_only=True)
    base = "B2_pca_fpn2"
    targets = [
        "B3_pca_fpn0_fpn2",
        "B4_pca_fpn1_fpn2",
        "B5_pca_fpn0_fpn1_fpn2",
        "A3_fpn2_native",
        "A5_fpn0_fpn2",
        "A6_fpn1_fpn2",
        "A7_fpn0_fpn1_fpn2",
    ]
    rows = []
    rng = np.random.default_rng(20261230)
    for t in targets:
        for m in [
            "foreground_macro_dice",
            "lv_cavity_dice",
            "myocardium_dice",
            "left_atrium_dice",
            "lv_epi_dice",
            "hard_background_fpr",
        ]:
            q = (
                p[p.config == base][["patient_id", m]]
                .merge(
                    p[p.config == t][["patient_id", m]],
                    on="patient_id",
                    suffixes=("_base", "_target"),
                )
                .dropna()
            )
            d = (q[f"{m}_target"] - q[f"{m}_base"]).to_numpy()
            boot = rng.choice(d, (a.resamples, len(d)), replace=True).mean(1)
            rows.append(
                {
                    "baseline": base,
                    "target": t,
                    "metric": m,
                    "n_patients": len(d),
                    "target_minus_baseline": d.mean(),
                    "ci95_low": np.percentile(boot, 2.5),
                    "ci95_high": np.percentile(boot, 97.5),
                }
            )
    pd.DataFrame(rows).to_csv(
        a.root / "phase_i5_pca_multiscale_vs_pca_fpn2.csv", index=False
    )
    print(
        pd.DataFrame(rows)
        .query("metric == 'foreground_macro_dice'")
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
