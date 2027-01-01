#!/usr/bin/env python3
"""Transformation controls for the full-dimensional FPN2 PCA effect."""

import argparse
import json
from pathlib import Path
import numpy as np

try:
    from complementarity_pca import fit_pca, transform
    from run_linear_probe import rows_from_camus
    from run_complementarity import train_one, evaluate
except ImportError:
    from .complementarity_pca import fit_pca, transform
    from .run_linear_probe import rows_from_camus
    from .run_complementarity import train_one, evaluate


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
    ap.add_argument("--resume", action="store_true")
    ap.add_argument(
        "--validation-weighting", choices=["frame", "legacy_batch"], default="frame"
    )
    a = ap.parse_args()
    cfg = json.loads(a.config.read_text())
    cfg["validation_weighting"] = a.validation_weighting
    rows = rows_from_camus(cfg["dataset_root"])
    from experiments.common.feature_cache import require_pooled_cache

    require_pooled_cache(a.cache, cfg, rows)
    tr = np.array([i for i, r in enumerate(rows) if r["split"] == "train"])
    va = np.array([i for i, r in enumerate(rows) if r["split"] == "validation"])
    labels = np.load(a.cache / "labels512.npy", mmap_mode="r")
    raw = np.load(a.cache / "fpn2.npy", mmap_mode="r")
    raw = np.asarray(raw, dtype="float32")
    params = fit_pca(raw, tr, out_dim=256, seed=20261230, max_tokens=50000)
    z = transform(raw, params)
    ev = np.maximum(params["explained_variance"][:256], 1e-6)
    rng = np.random.default_rng(20261230)
    q, _ = np.linalg.qr(rng.normal(size=(256, 256)))
    perm = rng.permutation(256)
    controls = {
        "raw_fpn2": lambda: raw,
        "pca_fpn2": lambda: z,
        "pca_whiten_fpn2": lambda: z / np.sqrt(ev)[None, :, None, None],
        "random_orthogonal_fpn2": lambda: np.einsum(
            "oc,nchw->nohw", q, raw, optimize=True
        ),
        "channel_shuffle_fpn2": lambda: raw[:, perm],
    }
    results = []
    for name, make in controls.items():
        feat = make()
        cfg["epochs"] = 30
        cfg["patience"] = 5
        for seed in (17, 29, 41):
            payload, _ = train_one(
                name,
                seed,
                feat,
                labels,
                rows,
                cfg,
                a.output_root,
                a.device,
                a.resume,
                cache=a.cache,
            )
            results.extend(
                evaluate(name, seed, payload, feat, labels, rows, va, a.device)
            )
        del feat
    import csv

    with (a.output_root / "frame_metrics.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    print("controls completed", len(controls), len(results))


if __name__ == "__main__":
    main()
