#!/usr/bin/env python3
"""Joint per-scale normalization and multiscale temporal correspondence."""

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
from run_linear_probe import rows_from_camus, metrics, prepare_gt

SEED = 20261230


def normalize(x, mean, std):
    return (np.asarray(x, dtype="float32") - mean[:, None, None]) / std[:, None, None]


def cosine(a, b):
    a = a.reshape(a.shape[0], -1)
    b = b.reshape(b.shape[0], -1)
    a = a / (np.linalg.norm(a, axis=0, keepdims=True) + 1e-6)
    b = b / (np.linalg.norm(b, axis=0, keepdims=True) + 1e-6)
    return a.T @ b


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
    stats = {}
    for name, x in [("fpn1", f1), ("fpn2", f2)]:
        z = np.asarray(x[tr], dtype="float32")
        stats[name] = (z.mean((0, 2, 3)), np.maximum(z.std((0, 2, 3)), 1e-6))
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
    configs = [
        ("raw_fpn2", None, None),
        ("whitened_fpn2", None, "fpn2"),
        ("fpn1_fpn2", "raw", "raw"),
        ("fpn1_whitened_fpn2", "raw", "fpn2"),
        ("whitened_fpn1_whitened_fpn2", "fpn1", "fpn2"),
    ]
    weights = (0, 0.25, 0.5, 0.75, 1)
    out = []
    for p, v, si, ti in pairs:
        for name, low_mode, high_mode in configs:
            alphas = (1.0,) if low_mode is None else weights
            for alpha in alphas:

                def feat(x, name, mode):
                    if name == "fpn1":
                        return (
                            normalize(x, *stats["fpn1"])
                            if mode == "fpn1"
                            else np.asarray(x, dtype="float32")
                        )
                    return (
                        normalize(x, *stats["fpn2"])
                        if mode == "fpn2"
                        else np.asarray(x, dtype="float32")
                    )

                if low_mode is None:
                    sim = cosine(
                        feat(f2[ti], "fpn2", high_mode), feat(f2[si], "fpn2", high_mode)
                    )
                    label = name
                else:
                    s1 = cosine(
                        feat(f1[ti], "fpn1", low_mode), feat(f1[si], "fpn1", low_mode)
                    )
                    s2 = cosine(
                        feat(f2[ti], "fpn2", high_mode), feat(f2[si], "fpn2", high_mode)
                    )
                    sim = (1 - alpha) * s1 + alpha * s2
                    label = name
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
    pd.DataFrame(out).to_csv(a.output_root / "frame_metrics.csv", index=False)
    meta = {
        "pairs": len(pairs),
        "rows": len(out),
        "fit_patients": "train only",
        "normalization": "independent channel mean/std per scale",
        "weights": list(weights),
        "configs": [x[0] for x in configs],
    }
    (a.output_root / "metadata.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
