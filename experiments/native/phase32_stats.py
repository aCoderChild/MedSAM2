"""Patient-paired inference. All contrasts are target minus reference."""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import ttest_1samp
import argparse, json

ROOT = Path("outputs/native_propagation/phase_iii2")
N = "M0_native"
C = "M2_coarse"
P = "M3_multiscale"
A = "M3a_pre"
W = "M4_white"
PRIMARY = [(A, P), (A, C), (W, C)]
FG = ["lv_cavity", "myocardium", "left_atrium"]
DICE = "foreground_macro_dice"
BLOCKS = ["endpoint", "sequential"]


def validate_grid(frame, manifest):
    names = {N, "M1_identity"} | {
        f"{name}_seed{seed}" for name in (C, P, A, W) for seed in (17, 29, 41)
    }
    if set(frame.adapter_mode) != names or len(frame) != 2800:
        raise ValueError("Incomplete three-seed comparison")
    keys = ["patient_id", "view", "protocol"]
    identity = ["frame_policy", "frame_ids", "frame_sha256", "n_frames"]
    if (
        len(manifest) != 200
        or manifest.duplicated(keys).any()
        or set(manifest.frame_policy) != {"unique_ed_es_v1"}
    ):
        raise ValueError("Invalid protocol manifest")
    if not set(identity) <= set(frame):
        raise ValueError("Missing frame provenance")
    if frame.duplicated(["adapter_mode", *keys]).any() or len(
        frame.merge(manifest, on=keys + identity, how="inner", validate="many_to_one")
    ) != len(frame):
        raise ValueError("Mixed frame policies or mismatched time points")
    for suffix in ["dice", "nsd", "boundary_f1", "hd95", "precision", "recall"]:
        cols = [k + "_" + suffix for k in FG + ["lv_epi"]]
        if not set(cols) <= set(frame):
            raise ValueError("Missing evaluation metrics")
        if suffix != "hd95" and not np.isfinite(frame[cols]).all().all():
            raise ValueError("Missing scores")


def prepare(frame):
    if "frame_policy" in frame and (
        frame.frame_policy.isna().any() or frame.frame_policy.nunique() != 1
    ):
        raise ValueError("Mixed frame policies")
    d = frame.copy()
    if d.duplicated(["protocol", "adapter_mode", "patient_id", "view"]).any():
        raise ValueError("Duplicate views")
    if (
        set(d["view"]) != {"2CH", "4CH"}
        or set(d.protocol) != set(BLOCKS)
        or d.patient_id.nunique() != 50
    ):
        raise ValueError("Cohort mismatch")
    for _, g in d.groupby("adapter_mode"):
        if len(g) != 200:
            raise ValueError("Incomplete protocol or view")
    metrics = ["hard_background_fpr"]
    for suffix in ["dice", "nsd", "boundary_f1", "hd95", "precision", "recall"]:
        cols = [c + "_" + suffix for c in FG]
        if not set(cols) <= set(d):
            continue
        key = "foreground_macro_" + suffix
        d[key] = d[cols].mean(axis=1, skipna=False)
        metrics.extend([key] + cols)
        if "lv_epi_" + suffix in d:
            metrics.append("lv_epi_" + suffix)
    if (
        not np.isfinite(
            d[[m for m in metrics if not m.endswith(("hd95", "precision", "recall"))]]
        )
        .all()
        .all()
    ):
        raise ValueError("Missing core records")
    return d, metrics


def estimate(x, metric):
    x = x.dropna().to_numpy(float)
    n = len(x)
    if n < 2:
        raise ValueError("Insufficient complete pairs")
    rng = np.random.default_rng(20261230)
    boot = x[rng.integers(n, size=(10000, n))].mean(1)
    benefit = -x if metric.endswith(("hd95", "fpr")) else x
    sd = x.std(ddof=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return dict(
        metric=metric,
        n_patients=n,
        excluded=50 - n,
        mean_difference=x.mean(),
        ci95_low=lo,
        ci95_high=hi,
        dz=x.mean() / sd if sd > 0 else np.nan,
        win=(benefit > 1e-6).sum(),
        tie=(abs(x) <= 1e-6).sum(),
        loss=(benefit < -1e-6).sum(),
        p_two_sided=ttest_1samp(x, 0).pvalue if sd > 0 else float(x.mean() == 0),
    )


def analyze(frame, seeds, out):
    out.mkdir(parents=True, exist_ok=True)
    d, metrics = prepare(frame)
    d.to_csv(out / "frame_metrics.csv", index=False)
    a = d.set_index(["adapter_mode", "protocol", "patient_id", "view"])[
        metrics
    ].sort_index()
    groups = {k: a.loc[k] for k in sorted(set(d.adapter_mode))}
    for name in [C, P, A, W]:
        names = [f"{name}_seed{s}" for s in seeds]
        if all(k in groups for k in names):
            groups[name] = sum(groups[k] for k in names) / len(names)
    if C not in groups or P not in groups:
        raise ValueError("Mismatched seed sets")
    if "M1_identity" in groups and not groups[N].equals(groups["M1_identity"]):
        raise ValueError("Identity failed")
    v = pd.concat(groups, names=["adapter_mode"])
    patient = (v.xs("2CH", level="view") + v.xs("4CH", level="view")) / 2
    patient.to_csv(out / "patient_metrics.csv")
    patient.groupby(level=[0, 1]).mean().to_csv(out / "metric_summary.csv")
    patient.groupby(level=[0, 1]).count().to_csv(out / "metric_counts.csv")
    v.groupby(level=["adapter_mode", "protocol", "view"]).mean().to_csv(
        out / "view_summary.csv"
    )
    rows = []
    inter = []
    views = []
    for target, base in [(C, N), (P, N), (P, C)] + PRIMARY + [(A, N), (W, N)]:
        if target not in groups or base not in groups:
            continue
        delta = patient.loc[target] - patient.loc[base]
        view_diff = groups[target] - groups[base]
        for m in metrics:
            label = dict(target=target, baseline=base)
            for prot in BLOCKS:
                rows.append(
                    dict(**label, protocol=prot, **estimate(delta.loc[prot, m], m))
                )
                for view in ["2CH", "4CH"]:
                    views.append(
                        dict(
                            **label,
                            protocol=prot,
                            view=view,
                            **estimate(
                                view_diff.loc[prot].xs(view, level="view")[m], m
                            ),
                        )
                    )
            inter.append(
                dict(
                    **label,
                    **estimate(
                        delta.loc["sequential", m] - delta.loc["endpoint", m], m
                    ),
                )
            )
    r = pd.DataFrame(rows)
    r["p_holm"] = np.nan
    idx = (
        r[
            (r.metric == DICE)
            & (r.protocol == "sequential")
            & pd.Series([(x.target, x.baseline) in PRIMARY for x in r.itertuples()])
        ]
        .sort_values("p_two_sided")
        .index
    )
    if len(idx) == 3 and len(seeds) == 3:
        r.loc[idx, "p_holm"] = np.minimum(
            1,
            np.maximum.accumulate(
                r.loc[idx, "p_two_sided"].values * np.arange(3, 0, -1)
            ),
        )
    r.to_csv(out / "paired_bootstrap.csv", index=False)
    pd.DataFrame(inter).to_csv(out / "temporal_interaction.csv", index=False)
    pd.DataFrame(views).to_csv(out / "view_paired.csv", index=False)
    (out / "statistics.json").write_text(
        json.dumps(
            dict(
                matched_seeds=seeds,
                frame_policy=(
                    d.frame_policy.iloc[0] if "frame_policy" in d else "historical"
                ),
                bootstrap=10000,
                random_seed=20261230,
                unit="patient",
                tie_tolerance=1e-6,
                primary=PRIMARY,
                policy="Holm for three sequential foreground Dice paired two-sided t tests at alpha .05 on three matched seeds. Percentile CIs are pointwise. Other comparisons exploratory.",
                missing="Complete pairs only after strict view and seed averaging. HD95 undefined for unilateral empty masks. Lower HD95 and FPR count as wins.",
            ),
            indent=2,
        )
    )
    print(pd.DataFrame(inter).query("metric==@DICE").to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", type=Path)
    args = parser.parse_args()
    if args.full:
        frame = pd.read_csv(args.full)
        validate_grid(frame, pd.read_csv(ROOT / "configurations/evaluation_frames.csv"))
        analyze(frame, [17, 29, 41], ROOT / "matched_three")
    else:
        analyze(
            pd.read_csv(ROOT.parent / "phase_iii1/analysis/frame_metrics.csv"),
            [17, 29],
            ROOT,
        )
