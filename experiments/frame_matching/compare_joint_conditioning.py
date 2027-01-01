#!/usr/bin/env python3
"""Phase II.4 joint multiscale and geometric conditioning matrix."""

from __future__ import annotations
import argparse
import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/representation"))
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn.functional as F
from complementarity_pca import fit_pca, transform
from run_linear_probe import rows_from_camus, metrics, prepare_gt

SEED = 20261230
WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)
METRICS = [
    "lv_cavity_dice",
    "myocardium_dice",
    "left_atrium_dice",
    "lv_epi_dice",
    "macro_dice",
    "hard_background_fpr",
]


def cosine(a, b):
    a = a.reshape(a.shape[0], -1)
    b = b.reshape(b.shape[0], -1)
    a = a / (np.linalg.norm(a, axis=0, keepdims=True) + 1e-6)
    b = b / (np.linalg.norm(b, axis=0, keepdims=True) + 1e-6)
    return a.T @ b


def norm_params(x, tr):
    z = np.asarray(x[tr], dtype="float32")
    return z.mean((0, 2, 3)), np.maximum(z.std((0, 2, 3)), 1e-6)


def norm(x, p):
    return (np.asarray(x, dtype="float32") - p[0][:, None, None]) / p[1][:, None, None]


def add_result(out, name, alpha, src, tgt, label, row):
    match = np.argmax(cosine(tgt, src), axis=1)
    grid = (
        F.interpolate(
            torch.from_numpy(np.asarray(label, dtype="int64"))[None, None].float(),
            (32, 32),
            mode="nearest",
        )[0, 0]
        .numpy()
        .reshape(-1)
    )
    pred = grid[match].reshape(32, 32).astype("uint8")
    gt = np.asarray(Image.open(io.BytesIO(row["mask"]["bytes"])).convert("L"))
    po = np.asarray(
        Image.fromarray(pred).resize(
            (gt.shape[1], gt.shape[0]), Image.Resampling.NEAREST
        )
    )
    spacing = (float(row["spacing_y"]), float(row["spacing_x"]))
    m = metrics(po, gt, spacing, prepared=prepare_gt(gt, spacing))
    m.update(
        {
            "representation": name,
            "alpha": alpha,
            "patient_id": row["patient_id"],
            "view": row["view"],
            "source_phase": "ED",
            "target_phase": "ES",
        }
    )
    out.append(m)


def bootstrap(frame, baseline, targets, out_path):
    rng = np.random.default_rng(SEED)
    rows = []
    base = frame[frame.representation == baseline].groupby("patient_id")[METRICS].mean()
    for target in targets:
        q = (
            frame[frame.representation == target]
            .groupby("patient_id")[METRICS]
            .mean()
            .join(base, lsuffix="_target", rsuffix="_base")
        )
        for m in METRICS:
            d = (q[f"{m}_target"] - q[f"{m}_base"]).dropna().to_numpy()
            if len(d) == 0:
                rows.append(
                    {
                        "baseline": baseline,
                        "target": target,
                        "metric": m,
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
            boot = rng.choice(d, (10000, len(d)), replace=True).mean(1)
            rows.append(
                {
                    "baseline": baseline,
                    "target": target,
                    "metric": m,
                    "n_patients": len(d),
                    "mean_difference": d.mean(),
                    "ci95_low": np.percentile(boot, 2.5),
                    "ci95_high": np.percentile(boot, 97.5),
                    "win": float((d > 0).mean()),
                    "tie": float(np.isclose(d, 0, atol=1e-6).mean()),
                    "loss": float((d < 0).mean()),
                }
            )
    pd.DataFrame(rows).to_csv(out_path, index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--config",
        type=Path,
        default=Path("experiments/representation/complementarity_config_latest.json"),
    )
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--output-root", type=Path, required=True)
    a = ap.parse_args()
    cfg = json.loads(a.config.read_text())
    rows = rows_from_camus(cfg["dataset_root"])
    from experiments.common.feature_cache import require_pooled_cache

    require_pooled_cache(a.cache, cfg, rows)
    tr = np.array([i for i, r in enumerate(rows) if r["split"] == "train"])
    labels = np.load(a.cache / "labels512.npy", mmap_mode="r")
    f1 = np.load(a.cache / "fpn1.npy", mmap_mode="r")
    f2 = np.load(a.cache / "fpn2.npy", mmap_mode="r")
    n1 = norm_params(f1, tr)
    n2 = norm_params(f2, tr)
    p1 = fit_pca(f1, tr, 256, SEED + 2, 50000)
    p2 = fit_pca(f2, tr, 256, SEED, 50000)
    p12 = fit_pca(
        np.concatenate(
            [np.asarray(f1, dtype="float32"), np.asarray(f2, dtype="float32")], 1
        ),
        tr,
        256,
        SEED + 1,
        50000,
    )
    f12 = np.concatenate(
        [np.asarray(f1, dtype="float32"), np.asarray(f2, dtype="float32")], 1
    )
    by = {
        (r["patient_id"], r["view"], r["phase"]): i
        for i, r in enumerate(rows)
        if r["split"] == "validation"
    }
    pairs = []
    for p in sorted({r["patient_id"] for r in rows if r["split"] == "validation"}):
        for v in ("2CH", "4CH"):
            if (p, v, "ED") in by and (p, v, "ES") in by:
                pairs.append((p, v, by[p, v, "ED"], by[p, v, "ES"]))
    out = []
    for p, v, si, ti in pairs:
        # J1-J3 single scale and J7-J8 joint 256-channel controls
        add_result(
            out,
            "J1_raw_fpn2",
            1.0,
            np.asarray(f2[si], dtype="float32"),
            np.asarray(f2[ti], dtype="float32"),
            labels[si],
            rows[ti],
        )
        zsi = transform(f2[si : si + 1], p2)[0]
        zti = transform(f2[ti : ti + 1], p2)[0]
        add_result(out, "J2_pca_fpn2", 1.0, zsi, zti, labels[si], rows[ti])
        add_result(
            out,
            "J3_pca_whitened_fpn2",
            1.0,
            zsi / np.sqrt(np.maximum(p2["explained_variance"], 1e-6))[:, None, None],
            zti / np.sqrt(np.maximum(p2["explained_variance"], 1e-6))[:, None, None],
            labels[si],
            rows[ti],
        )
        zsi = transform(f12[si : si + 1], p12)[0]
        zti = transform(f12[ti : ti + 1], p12)[0]
        add_result(
            out,
            "J7_joint_pca_whitened_256",
            1.0,
            zsi
            / np.sqrt(np.maximum(p12["explained_variance"][:256], 1e-6))[:, None, None],
            zti
            / np.sqrt(np.maximum(p12["explained_variance"][:256], 1e-6))[:, None, None],
            labels[si],
            rows[ti],
        )
        add_result(out, "J8_joint_pca_256", 1.0, zsi, zti, labels[si], rows[ti])
        for alpha in WEIGHTS:
            variants = [
                ("J4_raw_fpn1_fpn2", n1, n2),
                ("J5_fpn1_pca_whitened_fpn2", n1, ("pca2w", p2)),
                (
                    "J6_pca_whitened_fpn1_pca_whitened_fpn2",
                    ("pca1w", p1),
                    ("pca2w", p2),
                ),
            ]
            # fit pca1 once semantically, cache after first use
            for name, lo, hi in variants:
                if isinstance(lo, tuple) and isinstance(lo[0], str):
                    lsi = (
                        transform(f1[si : si + 1], lo[1])[0]
                        / np.sqrt(np.maximum(lo[1]["explained_variance"], 1e-6))[
                            :, None, None
                        ]
                    )
                    lti = (
                        transform(f1[ti : ti + 1], lo[1])[0]
                        / np.sqrt(np.maximum(lo[1]["explained_variance"], 1e-6))[
                            :, None, None
                        ]
                    )
                else:
                    lsi = norm(f1[si], lo)
                    lti = norm(f1[ti], lo)
                if isinstance(hi, tuple) and isinstance(hi[0], str):
                    hsi = (
                        transform(f2[si : si + 1], hi[1])[0]
                        / np.sqrt(np.maximum(hi[1]["explained_variance"], 1e-6))[
                            :, None, None
                        ]
                    )
                    hti = (
                        transform(f2[ti : ti + 1], hi[1])[0]
                        / np.sqrt(np.maximum(hi[1]["explained_variance"], 1e-6))[
                            :, None, None
                        ]
                    )
                else:
                    hsi = norm(f2[si], hi)
                    hti = norm(f2[ti], hi)
                # alpha is FPN2 weight per protocol
                sim = (1 - alpha) * cosine(lti, lsi) + alpha * cosine(hti, hsi)
                match = np.argmax(sim, axis=1)
                grid = (
                    F.interpolate(
                        torch.from_numpy(np.asarray(labels[si], dtype="int64"))[
                            None, None
                        ].float(),
                        (32, 32),
                        mode="nearest",
                    )[0, 0]
                    .numpy()
                    .reshape(-1)
                )
                pred = grid[match].reshape(32, 32).astype("uint8")
                gt = np.asarray(
                    Image.open(io.BytesIO(rows[ti]["mask"]["bytes"])).convert("L")
                )
                po = np.asarray(
                    Image.fromarray(pred).resize(
                        (gt.shape[1], gt.shape[0]), Image.Resampling.NEAREST
                    )
                )
                spacing = (float(rows[ti]["spacing_y"]), float(rows[ti]["spacing_x"]))
                m = metrics(po, gt, spacing, prepared=prepare_gt(gt, spacing))
                m.update(
                    {
                        "representation": name,
                        "alpha": alpha,
                        "patient_id": p,
                        "view": v,
                        "source_phase": "ED",
                        "target_phase": "ES",
                    }
                )
                out.append(m)
    a.output_root.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(out)
    frame.to_csv(a.output_root / "frame_metrics.csv", index=False)
    targets = sorted(set(frame.representation) - {"J3_pca_whitened_fpn2"})
    bootstrap(
        frame,
        "J3_pca_whitened_fpn2",
        targets,
        a.output_root / "paired_bootstrap_vs_j3.csv",
    )
    bootstrap(
        frame, "J1_raw_fpn2", targets, a.output_root / "paired_bootstrap_vs_j1.csv"
    )
    meta = {
        "pairs": len(pairs),
        "rows": len(frame),
        "unique_patients": frame.patient_id.nunique(),
        "fit_patients": "train only",
        "weights": list(WEIGHTS),
        "pca_fpn2": p2,
        "pca_joint": p12,
        "normalization": "per-scale train channel mean/std",
        "matching": "target-token to source-token cosine argmax",
        "metric_spacing": "spacing_y,spacing_x",
        "boundary_tolerance_mm": 2.0,
    }
    meta["pca_fpn2"] = {
        k: (v.tolist() if isinstance(v, np.ndarray) else v)
        for k, v in p2.items()
        if k not in ("components", "mean", "std")
    }
    meta["pca_joint"] = {
        k: (v.tolist() if isinstance(v, np.ndarray) else v)
        for k, v in p12.items()
        if k not in ("components", "mean", "std")
    }
    (a.output_root / "metadata.json").write_text(json.dumps(meta, indent=2))
    print(
        json.dumps(
            {
                "pairs": len(pairs),
                "rows": len(frame),
                "representations": frame.representation.nunique(),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
