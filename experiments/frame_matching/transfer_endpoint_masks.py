#!/usr/bin/env python3
"""Frozen ED-to-ES feature correspondence and mask transfer."""

import argparse
import csv
import json
import sys
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "representation"))
try:
    from run_linear_probe import rows_from_camus, metrics, prepare_gt
except ImportError:
    from ..representation.run_linear_probe import rows_from_camus, metrics, prepare_gt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--config",
        type=Path,
        default=Path("experiments/representation/complementarity_config_latest.json"),
    )
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--output-root", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    cfg = json.loads(a.config.read_text())
    rows = rows_from_camus(cfg["dataset_root"])
    from experiments.common.feature_cache import require_pooled_cache

    require_pooled_cache(a.cache, cfg, rows)
    labels = np.load(a.cache / "labels512.npy", mmap_mode="r")
    raw = {
        k: np.load(a.cache / f"{k}.npy", mmap_mode="r")
        for k in ("fpn0", "fpn1", "fpn2")
    }
    by = {
        (r["patient_id"], r["view"], r["phase"]): i
        for i, r in enumerate(rows)
        if r["split"] == "validation"
    }
    pairs = []
    for patient in sorted({r["patient_id"] for r in rows}):
        for view in sorted({r["view"] for r in rows if r["patient_id"] == patient}):
            if (patient, view, "ED") in by and (patient, view, "ES") in by:
                pairs.append(
                    (
                        patient,
                        view,
                        by[(patient, view, "ED")],
                        by[(patient, view, "ES")],
                    )
                )
    specs = {
        "FPN0": ("fpn0",),
        "FPN1": ("fpn1",),
        "FPN2": ("fpn2",),
        "FPN0+FPN2": ("fpn0", "fpn2"),
        "FPN1+FPN2": ("fpn1", "fpn2"),
        "FPN0+FPN1+FPN2": ("fpn0", "fpn1", "fpn2"),
    }
    out = []
    a.output_root.mkdir(parents=True, exist_ok=True)
    for name, sources in specs.items():
        for patient, view, si, ti in pairs:
            src = np.concatenate(
                [np.asarray(raw[s][si], dtype="float32") for s in sources], axis=0
            )
            tgt = np.concatenate(
                [np.asarray(raw[s][ti], dtype="float32") for s in sources], axis=0
            )
            c, h, w = src.shape
            sn = src.reshape(c, -1)
            tn = tgt.reshape(c, -1)
            sn /= np.maximum(np.linalg.norm(sn, axis=0, keepdims=True), 1e-6)
            tn /= np.maximum(np.linalg.norm(tn, axis=0, keepdims=True), 1e-6)
            match = np.argmax(tn.T @ sn, axis=1)
            srcmask = torch.from_numpy(np.asarray(labels[si], dtype="int64"))[
                None, None
            ].float()
            sm = (
                F.interpolate(srcmask, (32, 32), mode="nearest")[0, 0]
                .numpy()
                .reshape(-1)
            )
            pred = sm[match].reshape(32, 32).astype("uint8")
            target_gt = np.asarray(
                Image.open(__import__("io").BytesIO(rows[ti]["mask"]["bytes"])).convert(
                    "L"
                )
            )
            pred_orig = np.asarray(
                Image.fromarray(pred).resize(
                    (target_gt.shape[1], target_gt.shape[0]), Image.Resampling.NEAREST
                )
            )
            spacing = (float(rows[ti]["spacing_y"]), float(rows[ti]["spacing_x"]))
            m = metrics(
                pred_orig, target_gt, spacing, prepared=prepare_gt(target_gt, spacing)
            )
            m.update(
                {
                    "representation": name,
                    "patient_id": patient,
                    "view": view,
                    "source_phase": "ED",
                    "target_phase": "ES",
                }
            )
            out.append(m)
    with (a.output_root / "frame_metrics.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    # Patient-level summary and deterministic paired bootstrap against FPN2.
    import pandas as pd

    d = pd.DataFrame(out)
    metric = [
        "lv_cavity_dice",
        "myocardium_dice",
        "left_atrium_dice",
        "lv_epi_dice",
        "macro_dice",
        "hard_background_fpr",
    ]
    p = d.groupby(["representation", "patient_id"])[metric].mean().reset_index()
    p.to_csv(a.output_root / "patient_metrics.csv", index=False)
    rows_out = []
    rng = np.random.default_rng(20261230)
    base = p[p.representation == "FPN2"]
    for name in specs:
        if name == "FPN2":
            continue
        q = base.merge(
            p[p.representation == name], on="patient_id", suffixes=("_base", "_target")
        )
        for m in metric:
            diff = (q[f"{m}_target"] - q[f"{m}_base"]).to_numpy()
            boot = rng.choice(diff, (10000, len(diff)), replace=True).mean(1)
            rows_out.append(
                {
                    "baseline": "FPN2",
                    "target": name,
                    "metric": m,
                    "n_patients": len(diff),
                    "mean_difference": diff.mean(),
                    "ci95_low": np.percentile(boot, 2.5),
                    "ci95_high": np.percentile(boot, 97.5),
                }
            )
    pd.DataFrame(rows_out).to_csv(
        a.output_root / "paired_bootstrap_vs_fpn2.csv", index=False
    )
    (a.output_root / "metadata.json").write_text(
        json.dumps(
            {
                "checkpoint": cfg["checkpoint"],
                "manual_only": True,
                "pairs": len(pairs),
                "representations": list(specs),
                "matching": "target-token to source-token cosine argmax",
                "resolution": 32,
                "held_out_test_used": False,
            },
            indent=2,
        )
    )
    print(
        json.dumps(
            {"pairs": len(pairs), "representations": len(specs), "rows": len(out)},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
