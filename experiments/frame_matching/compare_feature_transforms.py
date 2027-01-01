#!/usr/bin/env python3
"""Controlled temporal transformations and multiscale similarity analysis."""

from __future__ import annotations
import argparse
import io
import json
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/representation"))
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn.functional as F

try:
    from run_linear_probe import rows_from_camus, metrics, prepare_gt
    from complementarity_pca import fit_pca, transform
except ImportError:
    from ..representation.run_linear_probe import rows_from_camus, metrics, prepare_gt
    from ..representation.complementarity_pca import fit_pca, transform

SEED = 20261230


def l2(x):
    return x / (np.linalg.norm(x, axis=0, keepdims=True) + 1e-6)


def sample_pca_raw(x, train, out_dim, seed):
    a = (
        np.asarray(x[train], dtype="float32")
        .transpose(0, 2, 3, 1)
        .reshape(-1, x.shape[1])
    )
    rng = np.random.default_rng(seed)
    ids = rng.choice(len(a), min(50000, len(a)), replace=False)
    z = a[ids] - a[ids].mean(0)
    _, s, vh = np.linalg.svd(z, full_matrices=False)
    return {
        "mean": a[ids].mean(0).astype("float32"),
        "components": vh[:out_dim].astype("float32"),
        "variance": (s * s / max(1, len(ids) - 1))[:out_dim].astype("float32"),
    }


def project(x, p, whiten=False):
    z = np.asarray(x, dtype="float32") - p["mean"][None, :, None, None]
    z = np.einsum("nchw,oc->nohw", z, p["components"], optimize=True)
    if whiten:
        z /= np.sqrt(np.maximum(p["variance"], 1e-6))[None, :, None, None]
    return z.astype("float32")


def write_csv(path, rows):
    if rows:
        fields = []
        for row in rows:
            for key in row:
                if key not in fields:
                    fields.append(key)
        with Path(path).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)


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
    for p in sorted({r["patient_id"] for r in rows if r["split"] == "validation"}):
        for v in sorted({r["view"] for r in rows if r["patient_id"] == p}):
            if (p, v, "ED") in by and (p, v, "ES") in by:
                pairs.append((p, v, by[p, v, "ED"], by[p, v, "ES"]))
    # Transformations are fit exclusively with training rows.
    train_stats = {}
    for k in raw:
        a0 = np.asarray(raw[k][tr], dtype="float32")
        train_stats[k] = (a0.mean((0, 2, 3)), np.maximum(a0.std((0, 2, 3)), 1e-6))
    pca2 = fit_pca(np.asarray(raw["fpn2"], dtype="float32"), tr, 256, SEED, 50000)
    pca2raw = sample_pca_raw(raw["fpn2"], tr, 256, SEED)
    concat12 = np.concatenate(
        [
            np.asarray(raw["fpn1"], dtype="float32"),
            np.asarray(raw["fpn2"], dtype="float32"),
        ],
        1,
    )
    concatall = np.concatenate(
        [
            np.asarray(raw["fpn0"], dtype="float32"),
            np.asarray(raw["fpn1"], dtype="float32"),
            np.asarray(raw["fpn2"], dtype="float32"),
        ],
        1,
    )
    pca12 = fit_pca(concat12, tr, 256, SEED + 1, 50000)
    pcaall = fit_pca(concatall, tr, 256, SEED + 2, 50000)
    rng = np.random.default_rng(SEED)
    q, _ = np.linalg.qr(rng.normal(size=(256, 256)))

    def make(name, i):
        f2 = np.asarray(raw["fpn2"][i], dtype="float32")
        f1 = np.asarray(raw["fpn1"][i], dtype="float32")
        f0 = np.asarray(raw["fpn0"][i], dtype="float32")
        m2, s2 = train_stats["fpn2"]
        return {
            "T1_raw_fpn2": f2,
            "T2_centered_fpn2": f2 - m2[:, None, None],
            "T3_standardized_fpn2": (f2 - m2[:, None, None]) / s2[:, None, None],
            "T4_pca_raw_fpn2": project(f2[None], pca2raw)[0],
            "T5_pca_fpn2": transform(f2[None], pca2)[0],
            "T6_pca_whiten_fpn2": transform(f2[None], pca2)[0]
            / np.sqrt(np.maximum(pca2["explained_variance"], 1e-6))[:, None, None],
            "T7_random_orthogonal_fpn2": np.einsum("oc,chw->ohw", q, f2),
            "T8_fpn0_fpn2": np.concatenate([f0, f2]),
            "T9_fpn1_fpn2": np.concatenate([f1, f2]),
            "T10_all_scales": np.concatenate([f0, f1, f2]),
            "T11_pca_fpn1_fpn2": transform(concat12[i : i + 1], pca12)[0],
            "T12_pca_all_scales": transform(concatall[i : i + 1], pcaall)[0],
        }

    out = []
    for p, v, si, ti in pairs:
        for name in [f"T{i}" for i in range(1, 13)]:
            # Map named item while keeping source and target transformations identical.
            src = make(name, si)[
                name
                + "_"
                + (
                    {
                        "T1": "raw_fpn2",
                        "T2": "centered_fpn2",
                        "T3": "standardized_fpn2",
                        "T4": "pca_raw_fpn2",
                        "T5": "pca_fpn2",
                        "T6": "pca_whiten_fpn2",
                        "T7": "random_orthogonal_fpn2",
                        "T8": "fpn0_fpn2",
                        "T9": "fpn1_fpn2",
                        "T10": "all_scales",
                        "T11": "pca_fpn1_fpn2",
                        "T12": "pca_all_scales",
                    }[name]
                )
            ]
            tgt = make(name, ti)[
                name
                + "_"
                + (
                    {
                        "T1": "raw_fpn2",
                        "T2": "centered_fpn2",
                        "T3": "standardized_fpn2",
                        "T4": "pca_raw_fpn2",
                        "T5": "pca_fpn2",
                        "T6": "pca_whiten_fpn2",
                        "T7": "random_orthogonal_fpn2",
                        "T8": "fpn0_fpn2",
                        "T9": "fpn1_fpn2",
                        "T10": "all_scales",
                        "T11": "pca_fpn1_fpn2",
                        "T12": "pca_all_scales",
                    }[name]
                )
            ]
            match = np.argmax(
                l2(tgt).reshape(tgt.shape[0], -1).T @ l2(src).reshape(src.shape[0], -1),
                axis=1,
            )
            sm = torch.from_numpy(np.asarray(labels[si], dtype="int64"))[
                None, None
            ].float()
            grid = F.interpolate(sm, (32, 32), mode="nearest")[0, 0].numpy().reshape(-1)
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
                    "patient_id": p,
                    "view": v,
                    "source_phase": "ED",
                    "target_phase": "ES",
                }
            )
            out.append(m)
        # Independently normalized weighted FPN1/FPN2 and FPN0/FPN2 sensitivity.
        for low, high, label in [
            ("fpn1", "fpn2", "W_FPN1_FPN2"),
            ("fpn0", "fpn2", "W_FPN0_FPN2"),
        ]:
            lo_s = np.asarray(raw[low][si], dtype="float32")
            hi_s = np.asarray(raw[high][si], dtype="float32")
            lo_t = np.asarray(raw[low][ti], dtype="float32")
            hi_t = np.asarray(raw[high][ti], dtype="float32")
            sims = [
                l2(lo_t.reshape(lo_t.shape[0], -1)).T
                @ l2(lo_s.reshape(lo_s.shape[0], -1)),
                l2(hi_t.reshape(hi_t.shape[0], -1)).T
                @ l2(hi_s.reshape(hi_s.shape[0], -1)),
            ]
            for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
                match = np.argmax((1 - alpha) * sims[0] + alpha * sims[1], axis=1)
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
                        "representation": label,
                        "alpha": alpha,
                        "patient_id": p,
                        "view": v,
                        "source_phase": "ED",
                        "target_phase": "ES",
                    }
                )
                out.append(m)
    a.output_root.mkdir(parents=True, exist_ok=True)
    write_csv(a.output_root / "frame_metrics.csv", out)
    d = pd.DataFrame(out)
    metric = [
        "lv_cavity_dice",
        "myocardium_dice",
        "left_atrium_dice",
        "lv_epi_dice",
        "macro_dice",
        "hard_background_fpr",
    ]
    base = d[d.representation == "T5"].groupby("patient_id")[metric].mean()
    rowsb = []
    rng = np.random.default_rng(SEED)
    for rep in sorted(set(d.representation) - {"T5_pca_fpn2"}):
        q = (
            d[d.representation == rep]
            .groupby("patient_id")[metric]
            .mean()
            .join(base, lsuffix="_target", rsuffix="_base")
        )
        for m in metric:
            diff = (q[f"{m}_target"] - q[f"{m}_base"]).dropna().to_numpy()
            if len(diff) == 0:
                rowsb.append(
                    {
                        "baseline": "T5_pca_fpn2",
                        "target": rep,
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
            boot = rng.choice(diff, (10000, len(diff)), replace=True).mean(1)
            rowsb.append(
                {
                    "baseline": "T5_pca_fpn2",
                    "target": rep,
                    "metric": m,
                    "n_patients": len(diff),
                    "mean_difference": diff.mean(),
                    "ci95_low": np.percentile(boot, 2.5),
                    "ci95_high": np.percentile(boot, 97.5),
                    "win": float((diff > 0).mean()),
                    "tie": float((np.isclose(diff, 0, atol=1e-6)).mean()),
                    "loss": float((diff < 0).mean()),
                }
            )
    write_csv(a.output_root / "paired_bootstrap_vs_t5.csv", rowsb)
    (a.output_root / "metadata.json").write_text(
        json.dumps(
            {
                "pairs": len(pairs),
                "transformations": [f"T{i}" for i in range(1, 13)],
                "weights": [0, 0.25, 0.5, 0.75, 1],
                "fit_patients": "train only",
                "test_used": False,
                "matching": "cosine nearest token",
            },
            indent=2,
        )
    )
    print(
        json.dumps(
            {"pairs": len(pairs), "rows": len(out), "representations": 12}, indent=2
        )
    )


if __name__ == "__main__":
    main()
