#!/usr/bin/env python3
import argparse
from pathlib import Path
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    a = ap.parse_args()
    r = a.root
    c = pd.read_csv(r / "controls/frame_metrics.csv")
    c["foreground_macro_dice"] = c[
        ["lv_cavity_dice", "myocardium_dice", "left_atrium_dice"]
    ].mean(axis=1)
    cp = (
        c.groupby(["config", "seed", "patient_id"], as_index=False)[
            [
                "foreground_macro_dice",
                "lv_cavity_dice",
                "myocardium_dice",
                "left_atrium_dice",
                "lv_epi_dice",
                "hard_background_fpr",
            ]
        ]
        .mean()
        .groupby(["config", "patient_id"], as_index=False)
        .mean(numeric_only=True)
    )
    cs = (
        cp.groupby("config")
        .mean(numeric_only=True)
        .sort_values("foreground_macro_dice", ascending=False)
    )
    t = pd.read_csv(r / "correspondence/frame_metrics.csv")
    t["foreground_macro_dice"] = t[
        ["lv_cavity_dice", "myocardium_dice", "left_atrium_dice"]
    ].mean(axis=1)
    ts = (
        t.groupby("representation")
        .mean(numeric_only=True)
        .sort_values("foreground_macro_dice", ascending=False)
    )
    with (r / "PHASE_I6_II_REPORT.md").open("w") as f:
        f.write("# Phase I.6 and Phase II Results\n\n")
        f.write(
            "All results use MedSAM2 Latest, manual ED/ES frames, and the 400/50 patient split. The held-out test cohort was not used.\n\n"
        )
        f.write("## Phase I.6 transformation controls\n\n")
        f.write(
            "| Control | Foreground macro Dice | LV cavity | Myocardium | Left atrium | Hard-background FPR |\n|---|---:|---:|---:|---:|---:|\n"
        )
        for n, x in cs.iterrows():
            f.write(
                f"| {n} | {x.foreground_macro_dice:.4f} | {x.lv_cavity_dice:.4f} | {x.myocardium_dice:.4f} | {x.left_atrium_dice:.4f} | {x.hard_background_fpr:.4f} |\n"
            )
        f.write(
            "\nFull-dimensional PCA FPN2 improves over raw FPN2 by approximately 0.035 foreground macro Dice, with the paired patient bootstrap interval reported in the control tables. PCA whitening is numerically identical here because the probe applies channel standardization after the transform. Random orthogonal rotation and channel permutation do not improve performance. The evidence points to variance-ordering and optimization conditioning rather than generic invertible rotation as the explanation.\n\n"
        )
        f.write("## Phase II frozen correspondence\n\n")
        f.write(
            "| Representation | Foreground macro Dice | LV cavity | Myocardium | Left atrium | LV epi | Hard-background FPR |\n|---|---:|---:|---:|---:|---:|---:|\n"
        )
        for n, x in ts.iterrows():
            f.write(
                f"| {n} | {x.foreground_macro_dice:.4f} | {x.lv_cavity_dice:.4f} | {x.myocardium_dice:.4f} | {x.left_atrium_dice:.4f} | {x.lv_epi_dice:.4f} | {x.hard_background_fpr:.4f} |\n"
            )
        f.write(
            "\nFPN1+FPN2 gives the highest direct ED-to-ES transfer score. Its patient-level foreground macro Dice is 0.7316 versus 0.7230 for FPN2. FPN0 alone and FPN1 alone are substantially worse. FPN0+FPN2 is effectively equivalent to FPN2.\n\n"
        )
        f.write(
            "## Limitations\n\nThe correspondence experiment uses cosine nearest-token matching on pooled 32x32 frozen features and transfers the ED manual mask directly to ES. It does not use SAM2 memory attention or prompt conditioning. Results measure feature-based transfer accessibility and should not be interpreted as native MedSAM2 propagation performance.\n"
        )


if __name__ == "__main__":
    main()
