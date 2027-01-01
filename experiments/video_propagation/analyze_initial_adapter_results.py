"""CAMUS validation analysis with paired patient bootstrap and matched seeds."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

CLASSES = ["lv_cavity", "myocardium", "left_atrium"]
METRICS = [f"{c}_{m}" for m in ("dice", "nsd") for c in CLASSES] + [
    "foreground_macro_dice",
    "foreground_macro_nsd",
    "lv_epi_dice",
    "macro_nsd",
    "hard_background_fpr",
]
PROTOCOLS = {"endpoint": "N2_endpoint_only", "sequential": "N1_sequential"}
SEEDS = (17, 29)
NATIVE, IDENTITY = "M0_native", "M1_identity"
COARSE, MULTI = "M2_coarse", "M3_multiscale"
PRIMARY = "foreground_macro_dice"


def load_frames(root):
    frames = []
    for path in sorted((root / "evaluation").glob("*/*/frame_metrics.csv")):
        run, protocol = path.parts[-3:-1]
        d = pd.read_csv(path)
        if not d.protocol.eq(PROTOCOLS[protocol]).all():
            raise ValueError(f"Incorrect protocol in {path}")
        if (
            len(d) != 100
            or d.patient_id.nunique() != 50
            or set(d["view"]) != {"2CH", "4CH"}
            or d.duplicated(["patient_id", "view"]).any()
        ):
            raise ValueError(f"Expected 50 patients each with both views in {path}")
        if (
            protocol == "sequential"
            and not (d.es_frame_index > d.ed_frame_index + 1).all()
        ):
            raise ValueError(f"No intermediate frame in {path}")
        for m in ("dice", "nsd"):
            d["foreground_macro_" + m] = d[[c + "_" + m for c in CLASSES]].mean(
                axis=1, skipna=False
            )
        if (
            not np.isfinite(d[METRICS]).all().all()
            or not d[METRICS].apply(lambda x: x.between(0, 1)).all().all()
        ):
            raise ValueError(f"Invalid measurements in {path}")
        frames.append(d.assign(adapter_mode=run, protocol=protocol))
    if not frames:
        raise ValueError("No evaluation files")
    frame = pd.concat(frames, ignore_index=True)
    if frame.patient_id.nunique() != 50:
        raise ValueError("Patient sets differ")
    return frame


def paired(diff, draws):
    if len(diff) != 50 or not np.isfinite(diff).all():
        raise ValueError("Incomplete patient pairing")
    lo, hi = np.percentile(diff[draws].mean(axis=1), [2.5, 97.5])
    return dict(
        n_patients=len(diff), mean_difference=diff.mean(), ci95_low=lo, ci95_high=hi
    )


def analyze(frame, out):
    out.mkdir(parents=True, exist_ok=True)
    runs = set(frame.adapter_mode)
    required = {NATIVE, IDENTITY, MULTI + "_seed41"} | {
        f"{mode}_seed{s}" for mode in (COARSE, MULTI) for s in SEEDS
    }
    if runs not in (required, required | {COARSE + "_seed41"}):
        raise ValueError(f"Unexpected or missing runs: {runs ^ required}")
    groups = {}
    for protocol in PROTOCOLS:
        for mode in sorted(runs):
            d = frame[(frame.protocol == protocol) & (frame.adapter_mode == mode)]
            if len(d) != 100:
                raise ValueError(f"Missing {protocol} {mode}")
            groups[protocol, mode] = d.set_index(["patient_id", "view"])[
                METRICS
            ].sort_index()
        if not groups[protocol, NATIVE].equals(groups[protocol, IDENTITY]):
            raise ValueError(f"Identity control differs for {protocol}")
        for mode in (COARSE, MULTI):
            groups[protocol, mode] = sum(
                groups[protocol, f"{mode}_seed{s}"] for s in SEEDS
            ) / len(SEEDS)
    views = pd.concat(groups, names=["protocol", "adapter_mode"]).reset_index()
    patient = views.groupby(["protocol", "adapter_mode", "patient_id"])[METRICS].mean()
    frame.to_csv(out / "frame_metrics.csv", index=False)
    patient.to_csv(out / "patient_metrics.csv")
    summary = patient.groupby(level=[0, 1]).mean()
    summary.to_csv(out / "metric_summary.csv")
    views.groupby(["protocol", "adapter_mode", "view"])[METRICS].mean().to_csv(
        out / "view_summary.csv"
    )
    draws = np.random.default_rng(20261230).integers(0, 50, size=(10000, 50))
    contrasts = [(IDENTITY, NATIVE), (COARSE, NATIVE), (MULTI, NATIVE), (MULTI, COARSE)]
    contrasts.extend((run, NATIVE) for run in sorted(runs) if "_seed" in run)
    contrasts.extend((f"{MULTI}_seed{s}", f"{COARSE}_seed{s}") for s in SEEDS)
    rows, interactions = [], []
    for target, base in contrasts:
        diffs = {}
        for protocol in PROTOCOLS:
            diff = patient.loc[(protocol, target), :] - patient.loc[(protocol, base), :]
            diffs[protocol] = diff
            for metric in METRICS:
                x = diff[metric].to_numpy()
                benefit = -x if metric == "hard_background_fpr" else x
                rows.append(
                    dict(
                        protocol=protocol,
                        target=target,
                        baseline=base,
                        metric=metric,
                        **paired(x, draws),
                        win=(benefit > 1e-6).mean(),
                        tie=(abs(benefit) <= 1e-6).mean(),
                        loss=(benefit < -1e-6).mean(),
                    )
                )
        if target == MULTI and base == COARSE:
            delta = diffs["sequential"] - diffs["endpoint"]
            for metric in METRICS:
                interactions.append(
                    dict(metric=metric, **paired(delta[metric].to_numpy(), draws))
                )
    comparisons = pd.DataFrame(rows)
    comparisons.to_csv(out / "paired_bootstrap.csv", index=False)
    pd.DataFrame(interactions).to_csv(out / "temporal_interaction.csv", index=False)
    manifest = dict(
        unique_patients=50,
        frame_rows=len(frame),
        adapters=sorted(runs),
        protocols=PROTOCOLS,
        matched_seeds=SEEDS,
        bootstrap_resamples=10000,
        bootstrap_seed=20261230,
        primary_metric=PRIMARY,
        identity_exact=True,
        aggregation="Equal weight across seeds 17 and 29 and both views within patient",
    )
    (out / "experiment_manifest.json").write_text(json.dumps(manifest, indent=2))
    report = [
        "# Phase III.1 CAMUS validation",
        "",
        "Both protocols use manual ED masks and score predictions at ES. Sequential propagation also uses intervening images. Each patient contributes both views. Foreground Dice averages LV cavity, myocardium and left atrium equally.",
        "",
        "M2 and M3 averages use seeds 17 and 29. Seed 41 is supplementary. M1 matches M0 exactly on the analyzed metrics.",
        "",
        "| Run | Endpoint Dice | Sequential Dice |",
        "|---|---:|---:|",
    ]
    for mode in sorted(runs | {COARSE, MULTI}):
        report.append(
            f"| {mode} | {summary.loc[('endpoint', mode), PRIMARY]:.5f} | {summary.loc[('sequential', mode), PRIMARY]:.5f} |"
        )
    report += [
        "",
        "## Paired foreground Dice differences",
        "",
        "Intervals use 10,000 percentile bootstrap samples of 50 patients. Each difference is target minus baseline. Intervals are unadjusted and conditional on the evaluated seeds.",
        "",
    ]
    for row in comparisons[comparisons.metric == PRIMARY].itertuples():
        report.append(
            f"- {row.protocol} {row.target} minus {row.baseline} {row.mean_difference:+.5f} (95% CI {row.ci95_low:+.5f} to {row.ci95_high:+.5f})"
        )
    r = next(i for i in interactions if i["metric"] == PRIMARY)
    report += [
        "",
        f"The sequential minus endpoint change in the M3 minus M2 gap was {r['mean_difference']:+.5f} (95% CI {r['ci95_low']:+.5f} to {r['ci95_high']:+.5f}).",
        "",
        "Foreground NSD uses a 2 mm tolerance. Hard-background FPR measures foreground predictions on background pixels within 2 mm of foreground. Lower FPR is better. These results cover validation patients only.",
    ]
    (out / "PHASE_III1_REPORT.md").write_text("\n".join(report) + "\n")
    print(summary[PRIMARY])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    analyze(load_frames(args.root), args.out)
