#!/usr/bin/env python3
"""Finalize summaries, paired CIs, and qualitative figures from saved probes."""

from __future__ import annotations
import csv
import io
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from run_linear_probe import rows_from_camus, load_mem, Probe, write_csv


def summarize(rows, keys):
    g = defaultdict(list)
    for r in rows:
        v = float(r["value"])
        if np.isfinite(v):
            g[tuple(r[k] for k in keys)].append(v)
    return [
        dict(
            zip(keys, k),
            mean=float(np.mean(v)),
            median=float(np.median(v)),
            sd=float(np.std(v, ddof=1)),
            iqr=float(np.percentile(v, 75) - np.percentile(v, 25)),
            n=len(v),
        )
        for k, v in g.items()
    ]


def finite_mean(values):
    a = np.asarray(values, dtype="float64")
    a = a[np.isfinite(a)]
    return float(np.mean(a)) if len(a) else float("nan")


def main():
    root = Path("outputs/representation/linear_probe")
    cfg = json.loads(
        Path("experiments/representation/linear_probe_config.json").read_text()
    )
    rows = rows_from_camus(cfg["dataset_root"])
    results = list(csv.DictReader((root / "patient_metrics.csv").open()))
    metric_names = [
        k
        for k in results[0]
        if k
        not in {
            "probe",
            "seed",
            "patient_id",
            "view",
            "phase",
            "split",
            "original_height",
            "original_width",
        }
    ]
    long = []
    for r in results:
        for m in metric_names:
            long.append(
                {
                    "probe": r["probe"],
                    "seed": r["seed"],
                    "patient_id": r["patient_id"],
                    "view": r["view"],
                    "phase": r["phase"],
                    "metric": m,
                    "value": r[m],
                }
            )
    write_csv(root / "metrics_long.csv", long)
    # Aggregate frames to one patient-level value before reporting primary summaries.
    pvals = defaultdict(list)
    for r in results:
        for m in metric_names:
            pvals[(r["probe"], r["patient_id"], m)].append(float(r[m]))
    patient_long = [
        {"probe": p, "patient_id": pat, "metric": m, "value": finite_mean(v)}
        for (p, pat, m), v in pvals.items()
    ]
    write_csv(root / "patient_metrics_aggregated.csv", patient_long)
    write_csv(
        root / "patient_metric_summary.csv",
        summarize(patient_long, ["probe", "metric"]),
    )
    phasevals = defaultdict(list)
    for r in results:
        for m in metric_names:
            phasevals[(r["probe"], r["patient_id"], r["phase"], r["view"], m)].append(
                float(r[m])
            )
    patient_phase = [
        {
            "probe": p,
            "patient_id": pat,
            "phase": ph,
            "view": view,
            "metric": m,
            "value": finite_mean(v),
        }
        for (p, pat, ph, view, m), v in phasevals.items()
    ]
    write_csv(
        root / "patient_metric_by_phase_view.csv",
        summarize(patient_phase, ["probe", "metric", "phase", "view"]),
    )
    # Keep frame-level summaries separately for diagnostics.
    write_csv(
        root / "metric_summary_frame_level.csv", summarize(long, ["probe", "metric"])
    )
    write_csv(
        root / "metric_by_phase_view_frame_level.csv",
        summarize(long, ["probe", "metric", "phase", "view"]),
    )
    pm = defaultdict(list)
    for r in results:
        for m in metric_names:
            pm[(r["probe"], r["patient_id"], m)].append(float(r[m]))
    pm = {k: np.mean(v) for k, v in pm.items()}
    probes = sorted({r["probe"] for r in results})
    paired = []
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    for m in metric_names:
        for ia in range(len(probes)):
            for ib in range(ia + 1, len(probes)):
                d = np.asarray(
                    [
                        pm[(probes[ib], pat, m)] - pm[(probes[ia], pat, m)]
                        for pat in {k[1] for k in pm if k[2] == m}
                        if (probes[ia], pat, m) in pm and (probes[ib], pat, m) in pm
                    ]
                )
                d = d[np.isfinite(d)]
                if len(d) < 10:
                    continue
                boots = rng.choice(d, (10000, len(d)), replace=True).mean(axis=1)
                paired.append(
                    {
                        "metric": m,
                        "probe_a": probes[ia],
                        "probe_b": probes[ib],
                        "n_patients": len(d),
                        "mean_difference_b_minus_a": d.mean(),
                        "median_difference": np.median(d),
                        "ci95_low": np.percentile(boots, 2.5),
                        "ci95_high": np.percentile(boots, 97.5),
                    }
                )
    write_csv(root / "paired_bootstrap.csv", paired)
    # Seed-averaged patient-level paired intervals for the primary comparisons.
    seed_patient = defaultdict(list)
    for r in results:
        base = r["probe"].rsplit("_seed", 1)[0]
        for m in metric_names:
            seed_patient[(base, r["patient_id"], m)].append(float(r[m]))
    seed_patient = {k: finite_mean(v) for k, v in seed_patient.items()}
    bases = sorted({k[0] for k in seed_patient})
    paired_avg = []
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    for m in metric_names:
        for ia in range(len(bases)):
            for ib in range(ia + 1, len(bases)):
                d = np.asarray(
                    [
                        seed_patient[(bases[ib], pat, m)]
                        - seed_patient[(bases[ia], pat, m)]
                        for pat in {k[1] for k in seed_patient if k[2] == m}
                        if (bases[ia], pat, m) in seed_patient
                        and (bases[ib], pat, m) in seed_patient
                    ]
                )
                d = d[np.isfinite(d)]
                if len(d) < 10:
                    continue
                boots = rng.choice(d, (10000, len(d)), replace=True).mean(axis=1)
                paired_avg.append(
                    {
                        "metric": m,
                        "probe_a": bases[ia],
                        "probe_b": bases[ib],
                        "n_patients": len(d),
                        "mean_difference_b_minus_a": d.mean(),
                        "median_difference": np.median(d),
                        "ci95_low": np.percentile(boots, 2.5),
                        "ci95_high": np.percentile(boots, 97.5),
                    }
                )
    write_csv(root / "paired_bootstrap_seed_averaged.csv", paired_avg)
    # Qualitative level-2 seed-17 examples.
    cache = root / "cache"
    feat = load_mem(cache, "fpn_level2")
    payload = torch.load(
        root / "checkpoints" / "fpn_level2_native_seed17.pt",
        map_location="cpu",
        weights_only=False,
    )
    model = Probe(256)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    val = [(i, r) for i, r in enumerate(rows) if r["split"] == "validation"]
    chosen = []
    for i, r in val:
        if r["patient_id"] not in chosen:
            chosen.append(r["patient_id"])
    for pat in chosen[:8]:
        i, r = next((i, r) for i, r in val if r["patient_id"] == pat)
        gt = np.asarray(Image.open(io.BytesIO(r["mask"]["bytes"])).convert("L"))
        im = Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB")
        x = torch.from_numpy(np.asarray(feat[i], dtype="float32"))[None]
        x = (
            x - torch.from_numpy(payload["mean"])[None, :, None, None]
        ) / torch.from_numpy(payload["std"])[None, :, None, None]
        with torch.inference_mode():
            pred512 = (
                F.interpolate(
                    model(x), size=(512, 512), mode="bilinear", align_corners=False
                )[0]
                .argmax(0)
                .numpy()
                .astype("uint8")
            )
        pred = np.asarray(
            Image.fromarray(pred512).resize(
                (gt.shape[1], gt.shape[0]), Image.Resampling.NEAREST
            )
        )
        fgerr = (pred > 0) != (gt > 0)
        fig, ax = plt.subplots(1, 4, figsize=(12, 3))
        ax[0].imshow(im)
        ax[0].set_title(f"{pat} {r['view']} {r['phase']}")
        ax[1].imshow(gt, vmin=0, vmax=3, cmap="tab10")
        ax[1].set_title("ground truth")
        ax[2].imshow(pred, vmin=0, vmax=3, cmap="tab10")
        ax[2].set_title("prediction")
        ax[3].imshow(fgerr, cmap="Reds")
        ax[3].set_title("foreground error")
        [a.axis("off") for a in ax]
        fig.tight_layout()
        fig.savefig(
            root / "qualitative" / f"{pat}_{r['view']}_{r['phase']}.png", dpi=150
        )
        plt.close(fig)
    print(
        json.dumps(
            {
                "patient_metrics": len(results),
                "paired_comparisons": len(paired),
                "qualitative_figures": len(chosen[:8]),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
