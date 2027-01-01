#!/usr/bin/env python3
"""Audit and summarize Phase II.2-II.3 temporal correspondence outputs."""

from pathlib import Path
import json
import numpy as np
import pandas as pd

METRICS = [
    "lv_cavity_dice",
    "myocardium_dice",
    "left_atrium_dice",
    "lv_epi_dice",
    "macro_dice",
    "hard_background_fpr",
]


def bootstrap_table(frame, baseline="T5", seed=20261230, n_boot=10000):
    rng = np.random.default_rng(seed)
    base = frame[frame.representation == baseline].groupby("patient_id")[METRICS].mean()
    rows = []
    for rep in sorted(set(frame.representation) - {baseline}):
        target = (
            frame[frame.representation == rep].groupby("patient_id")[METRICS].mean()
        )
        q = target.join(base, lsuffix="_target", rsuffix="_base", how="inner")
        for metric in METRICS:
            diff = (q[f"{metric}_target"] - q[f"{metric}_base"]).dropna().to_numpy()
            if len(diff) == 0:
                rows.append(
                    {
                        "baseline": baseline,
                        "target": rep,
                        "metric": metric,
                        "n_patients": 0,
                        "mean_difference": np.nan,
                        "ci95_low": np.nan,
                        "ci95_high": np.nan,
                        "win": np.nan,
                        "tie": np.nan,
                        "loss": np.nan,
                    }
                )
                continue
            boot = rng.choice(diff, (n_boot, len(diff)), replace=True).mean(1)
            rows.append(
                {
                    "baseline": baseline,
                    "target": rep,
                    "metric": metric,
                    "n_patients": len(diff),
                    "mean_difference": diff.mean(),
                    "ci95_low": np.percentile(boot, 2.5),
                    "ci95_high": np.percentile(boot, 97.5),
                    "win": (diff > 0).mean(),
                    "tie": np.isclose(diff, 0, atol=1e-6).mean(),
                    "loss": (diff < 0).mean(),
                }
            )
    return pd.DataFrame(rows)


def main(root="outputs/temporal_correspondence/ii23"):
    root = Path(root)
    frame = pd.read_csv(root / "frame_metrics.csv")
    audit = {
        "frame_rows": len(frame),
        "unique_patients": frame.patient_id.nunique(),
        "representations": frame.representation.value_counts().to_dict(),
        "views": frame.view.value_counts().to_dict(),
        "alpha_rows": int(frame.alpha.notna().sum()) if "alpha" in frame else 0,
        "alpha_values": sorted(frame.alpha.dropna().unique().tolist())
        if "alpha" in frame
        else [],
    }
    boot = bootstrap_table(frame)
    boot.to_csv(root / "paired_bootstrap_vs_t5_recomputed.csv", index=False)
    means = (
        frame.groupby("representation")[METRICS]
        .mean()
        .sort_values("macro_dice", ascending=False)
    )
    means.to_csv(root / "representation_means.csv")
    report = [
        "# Phase II.2-II.3 audit",
        "",
        f"Frame rows: {len(frame)}",
        f"Unique validation patients: {frame.patient_id.nunique()}",
        "",
        "## Configuration counts",
        frame.representation.value_counts().to_string(),
        "",
        "## Mean metrics",
        means.to_markdown(),
        "",
        "## Bootstrap validity",
        f"Valid paired rows: {(boot.n_patients > 0).sum()} / {len(boot)}",
        f"Zero-patient rows: {(boot.n_patients == 0).sum()}",
    ]
    (root / "PHASE_II23_AUDIT.md").write_text("\n".join(report))
    (root / "audit_metadata.json").write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
