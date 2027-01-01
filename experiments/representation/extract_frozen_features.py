#!/usr/bin/env python3
"""Frozen multiscale MedSAM2 representation pilot on manual CAMUS ED/ES frames.

This script calls the existing model construction code without modifying model
classes or weights. It records raw Hiera outputs, pre-projection FPN outputs,
and decoder-facing features, then fits one shared PCA basis per representation
location across the pilot samples.
"""

from __future__ import annotations
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
import numpy as np
from experiments.common.feature_cache import frozen_pyramid, decoder_maps
import pyarrow.parquet as pq
from PIL import Image
import torch
from sklearn.decomposition import PCA
from sam2.build_sam import build_sam2

MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32)[:, None, None]
STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32)[:, None, None]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def image_tensor(data, resolution):
    im = Image.open(io.BytesIO(data)).convert("RGB")
    original_hw = (im.height, im.width)
    arr = np.asarray(im.resize((resolution, resolution)))
    x = torch.from_numpy(arr.copy()).permute(2, 0, 1).float() / 255.0
    return (x - MEAN) / STD, original_hw, im


def nearest_mask(data, resolution):
    im = Image.open(io.BytesIO(data)).convert("L")
    arr = np.asarray(
        im.resize((resolution, resolution), resample=Image.Resampling.NEAREST),
        dtype=np.uint8,
    )
    return arr, (im.height, im.width)


def collect_rows(cfg):
    files = sorted(
        (Path(cfg["dataset_root"]) / "ed_es").glob(f"{cfg['split']}-*.parquet")
    )
    rows = []
    for p in files:
        rows.extend(pq.read_table(p).to_pylist())
    selected = set(cfg["patients"])
    rows = [
        r
        for r in rows
        if r["patient_id"] in selected
        and r["gt_manual"]
        and r["phase"] in cfg["phases"]
    ]
    rows.sort(
        key=lambda r: (r["patient_id"], r["view"], cfg["phases"].index(r["phase"]))
    )
    expected = {(p, v) for p in cfg["patients"] for v in ("2CH", "4CH")}
    found = {(r["patient_id"], r["view"]) for r in rows}
    return rows, sorted(expected - found)


def feature_dict(model, x):
    with torch.inference_mode():
        hiera, fpn = frozen_pyramid(model, x)
        raw = {f"stage{i + 1}": z for i, z in enumerate(hiera)}
        pre = {f"level{i}": z for i, z in enumerate(fpn)}
        dec = decoder_maps(model, fpn)
    return (
        {"raw_hiera": raw, "pre_projection_fpn": pre, "decoder_facing": dec},
        hiera,
        fpn,
        dec,
    )


def describe(features, resolution):
    out = []
    for space, levels in features.items():
        for location, z in levels.items():
            _, c, h, w = z.shape
            out.append(
                {
                    "representation_space": space,
                    "location": location,
                    "shape": f"{c}x{h}x{w}",
                    "channels": c,
                    "height": h,
                    "width": w,
                    "spatial_stride": resolution // h,
                    "dtype": str(z.dtype).replace("torch.", ""),
                }
            )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--config",
        type=Path,
        default=Path("experiments/representation/feature_extraction_config.json"),
    )
    ap.add_argument("--device", default=None)
    ap.add_argument("--keep-features", action="store_true")
    args = ap.parse_args()
    cfg = json.loads(args.config.read_text())
    device = args.device or cfg.get("device", "cpu")
    out = Path(cfg["output_root"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "features").mkdir(exist_ok=True)
    (out / "pca_maps").mkdir(exist_ok=True)
    (out / "visualizations").mkdir(exist_ok=True)
    rows, missing = collect_rows(cfg)
    if missing:
        print("Unavailable patient/view pairs:", missing)
    if not rows:
        raise RuntimeError("No manual ED/ES rows selected")
    ckpt = Path(cfg["checkpoint"])
    ckpt_hash = sha256(ckpt)
    model = build_sam2(
        cfg["sam2_config"], str(ckpt), device=device, apply_postprocessing=False
    )
    model.eval()
    model.requires_grad_(False)
    before = hashlib.sha256(
        b"".join(
            v.detach().cpu().numpy().tobytes()
            for _, v in sorted(model.state_dict().items())
        )
    ).hexdigest()
    resolution = int(cfg["input_resolution"])
    all_features = {}
    metadata = []
    checks = []
    images = {}
    masks = {}
    for idx, row in enumerate(rows):
        key = f"{row['patient_id']}_{row['view']}_{row['phase']}"
        x, orig_hw, im = image_tensor(row["image"]["bytes"], resolution)
        x = x.unsqueeze(0).to(device)
        mask, mask_hw = nearest_mask(row["mask"]["bytes"], resolution)
        with torch.inference_mode():
            feats, _, _, _ = feature_dict(model, x)
        cpu = {
            s: {l: z.detach().cpu().float() for l, z in levels.items()}
            for s, levels in feats.items()
        }
        all_features[key] = cpu
        images[key] = im
        masks[key] = mask
        finite = all(
            torch.isfinite(z).all().item()
            for levels in cpu.values()
            for z in levels.values()
        )
        for space, levels in cpu.items():
            for loc, z in levels.items():
                _, c, h, w = z.shape
                metadata.append(
                    {
                        "sample_id": key,
                        "patient_id": row["patient_id"],
                        "view": row["view"],
                        "phase": row["phase"],
                        "frame_index": row["frame_index"],
                        "representation_space": space,
                        "location": loc,
                        "channels": c,
                        "height": h,
                        "width": w,
                        "spatial_stride": resolution // h,
                        "dtype": str(z.dtype).replace("torch.", ""),
                        "mean": float(z.mean()),
                        "std": float(z.std()),
                        "norm_l2": float(torch.linalg.vector_norm(z)),
                        "finite": finite,
                        "original_height": orig_hw[0],
                        "original_width": orig_hw[1],
                        "mask_original_height": mask_hw[0],
                        "mask_original_width": mask_hw[1],
                        "mask_unique_values": ",".join(
                            map(str, np.unique(mask).tolist())
                        ),
                    }
                )
        if args.keep_features:
            np.savez_compressed(
                out / "features" / f"{key}.npz",
                **{
                    f"{s}__{l}": z.numpy()[0]
                    for s, levels in cpu.items()
                    for l, z in levels.items()
                },
            )
    # Determinism check on first sample and complete model hash check.
    first = rows[0]
    x, _, _ = image_tensor(first["image"]["bytes"], resolution)
    x = x.unsqueeze(0).to(device)
    with torch.inference_mode():
        repeat, _, _, _ = feature_dict(model, x)
    repeat_max = 0.0
    for s, levels in repeat.items():
        for l, z in levels.items():
            repeat_max = max(
                repeat_max,
                float(
                    (
                        z.detach().cpu()
                        - all_features[
                            f"{first['patient_id']}_{first['view']}_{first['phase']}"
                        ][s][l]
                    )
                    .abs()
                    .max()
                ),
            )
    after = hashlib.sha256(
        b"".join(
            v.detach().cpu().numpy().tobytes()
            for _, v in sorted(model.state_dict().items())
        )
    ).hexdigest()
    checks = [
        {
            "check": "finite_features",
            "passed": all(m["finite"] for m in metadata),
            "detail": "all extracted tensors finite",
        },
        {
            "check": "feature_alignment",
            "passed": all(
                m["height"] == resolution // m["spatial_stride"]
                and m["width"] == resolution // m["spatial_stride"]
                for m in metadata
            ),
            "detail": "spatial dimensions match recorded stride",
        },
        {
            "check": "deterministic_repeat",
            "passed": repeat_max <= float(cfg["determinism_tolerance"]),
            "detail": f"max_abs_difference={repeat_max:.3g}",
        },
        {
            "check": "weights_unchanged",
            "passed": before == after,
            "detail": f"before={before} after={after}",
        },
        {
            "check": "manual_only",
            "passed": all(r["gt_manual"] and r["source"] == "endpoint" for r in rows),
            "detail": "only ed_es manual rows selected",
        },
        {
            "check": "split_is_development",
            "passed": all(r["split"] == cfg["split"] for r in rows),
            "detail": f"split={cfg['split']}",
        },
    ]
    # Shared PCA per space/location with channel standardization and global display ranges.
    pca_meta = []
    for space in ("raw_hiera", "pre_projection_fpn", "decoder_facing"):
        locations = sorted({l for k in all_features for l in all_features[k][space]})
        for loc in locations:
            mats = [
                all_features[k][space][loc][0]
                .permute(1, 2, 0)
                .reshape(-1, all_features[k][space][loc].shape[1])
                .numpy()
                for k in all_features
            ]
            X = np.concatenate(mats, axis=0)
            maxv = int(cfg.get("pca_max_vectors_per_location", 1000000))
            if len(X) > maxv:
                X = X[np.linspace(0, len(X) - 1, maxv, dtype=int)]
            mean = X.mean(0)
            std = X.std(0)
            std[std < 1e-8] = 1
            pca = PCA(
                n_components=int(cfg.get("pca_components", 3)), random_state=0
            ).fit((X - mean) / std)
            maps = []
            for key in all_features:
                z = all_features[key][space][loc][0]
                h, w = z.shape[-2:]
                y = pca.transform(
                    ((z.permute(1, 2, 0).reshape(-1, z.shape[0]).numpy() - mean) / std)
                ).reshape(h, w, -1)
                maps.append(y)
            flat = np.concatenate([m.reshape(-1, m.shape[-1]) for m in maps])
            lo = np.percentile(flat, 1, axis=0)
            hi = np.percentile(flat, 99, axis=0)
            np.savez_compressed(
                out / "pca_maps" / f"{space}__{loc}.npz",
                mean=mean,
                std=std,
                components=pca.components_,
                explained_variance_ratio=pca.explained_variance_ratio_,
                lo=lo,
                hi=hi,
            )
            pca_meta.append(
                {
                    "representation_space": space,
                    "location": loc,
                    "n_vectors_fit": len(X),
                    "n_channels": X.shape[1],
                    "explained_variance_ratio": ",".join(
                        f"{v:.6f}" for v in pca.explained_variance_ratio_
                    ),
                    "display_low": ",".join(f"{v:.6g}" for v in lo),
                    "display_high": ",".join(f"{v:.6g}" for v in hi),
                }
            )
            for key, y in zip(all_features, maps):
                np.save(
                    out / "pca_maps" / f"{key}__{space}__{loc}.npy", y.astype("float32")
                )
    # Visualizations use the shared PCA basis and shared location-specific 1-99% bounds.
    import matplotlib.pyplot as plt

    for key in all_features:
        fig, axs = plt.subplots(
            1,
            2 + sum(len(v) for v in all_features[key].values()),
            figsize=(3 * (2 + sum(len(v) for v in all_features[key].values())), 3),
        )
        axs[0].imshow(images[key], cmap="gray")
        axs[0].set_title(key)
        axs[1].imshow(masks[key], vmin=0, vmax=3, cmap="tab10")
        axs[1].set_title("manual mask")
        ai = 2
        for space in ("raw_hiera", "pre_projection_fpn", "decoder_facing"):
            for loc in sorted(all_features[key][space]):
                y = np.load(out / "pca_maps" / f"{key}__{space}__{loc}.npy")
                p = np.load(out / "pca_maps" / f"{space}__{loc}.npz")
                rgb = np.clip((y - p["lo"]) / (p["hi"] - p["lo"] + 1e-8), 0, 1)
                axs[ai].imshow(rgb)
                axs[ai].set_title(f"{space}\n{loc}")
                ai += 1
        for ax in axs:
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(out / "visualizations" / f"{key}.png", dpi=150)
        plt.close(fig)
    (out / "metadata.json").write_text(
        json.dumps(
            {
                "checkpoint": str(ckpt),
                "checkpoint_sha256": ckpt_hash,
                "sam2_config": cfg["sam2_config"],
                "input_resolution": resolution,
                "patients": cfg["patients"],
                "n_samples": len(rows),
                "missing_patient_views": missing,
                "checks": checks,
                "determinism_max_abs_difference": repeat_max,
            },
            indent=2,
        )
    )
    with (out / "feature_manifest.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(metadata[0]))
        w.writeheader()
        w.writerows(metadata)
    with (out / "pca_manifest.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(pca_meta[0]))
        w.writeheader()
        w.writerows(pca_meta)
    with (out / "validation_checks.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(checks[0]))
        w.writeheader()
        w.writerows(checks)
    print(
        json.dumps(
            {
                "output_root": str(out),
                "samples": len(rows),
                "feature_locations": len(metadata),
                "checks_passed": all(x["passed"] for x in checks),
                "checkpoint_sha256": ckpt_hash,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
