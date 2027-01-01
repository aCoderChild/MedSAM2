#!/usr/bin/env python3
"""Phase I.5 multiscale complementarity driver.

The encoder is used only for one frozen pooled-feature extraction pass. Every
experiment after that point trains an independent four-class 1x1 convolution.
"""

from __future__ import annotations
import argparse
import csv
import hashlib
import io
import json
import random
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from run_linear_probe import (
        rows_from_camus,
        image_data,
        mask_data,
        prepare_gt,
        metrics,
        sha256,
    )
except ImportError:
    from .run_linear_probe import (
        rows_from_camus,
        image_data,
        mask_data,
        prepare_gt,
        metrics,
        sha256,
    )
from sam2.build_sam import build_sam2

try:
    from complementarity_matrix import ALL_SPECS, SEEDS
    from complementarity_pca import fit_pca, transform, save_pca
    from complementarity_driver import capture_rng, restore_rng
except ImportError:
    from .complementarity_matrix import ALL_SPECS, SEEDS
    from .complementarity_pca import fit_pca, transform, save_pca
    from .complementarity_driver import capture_rng, restore_rng

from experiments.common.run_state import probe_key, probe_state, save_probe, finish

LABELS = (1, 2, 3)


def write_csv(path, rows):
    path = Path(path)
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


from experiments.common.camus import split_indices
from experiments.common.feature_cache import (
    pooled_manifest,
    frozen_pyramid,
    validate_cache,
    write_metadata,
)


def pooled_cache(cfg, out, device, rows):
    cache = Path(out) / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    n = len(rows)
    expected = pooled_manifest(cfg, rows)
    shapes = expected["shapes"]
    meta_path = cache / "metadata.json"
    if validate_cache(cache, expected, meta_path.name):
        return cache, json.loads(meta_path.read_text())
    if meta_path.exists():
        raise ValueError(
            "Stale pooled cache. Preserve it and choose another output root."
        )
    model = build_sam2(
        cfg["sam2_config"], cfg["checkpoint"], device=device, apply_postprocessing=False
    )
    model.eval()
    model.requires_grad_(False)
    h = hashlib.sha256()
    for t in model.image_encoder.state_dict().values():
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    enc_sha = h.hexdigest()
    mm = {
        k: np.lib.format.open_memmap(
            cache / f"{k}.npy", mode="w+", dtype=expected["dtypes"][k], shape=shape
        )
        for k, shape in shapes.items()
    }
    with torch.inference_mode():
        for i, r in enumerate(rows):
            x, im = image_data(r["image"]["bytes"], 512)
            mask, _ = mask_data(r["mask"]["bytes"], 512)
            _, fs = frozen_pyramid(model, x[None].to(device))
            assert [list(t.shape[-3:]) for t in fs] == [
                [256, 128, 128],
                [256, 64, 64],
                [256, 32, 32],
            ]
            for j, t in enumerate(fs):
                mm[f"fpn{j}"][i] = (
                    F.adaptive_avg_pool2d(t.float(), (32, 32))[0]
                    .cpu()
                    .numpy()
                    .astype("float16")
                )
            mm["labels512"][i] = mask.numpy()
            if (i + 1) % 100 == 0:
                print(f"cached {i + 1}/{n}", flush=True)
    for v in mm.values():
        v.flush()
    h2 = hashlib.sha256()
    for t in model.image_encoder.state_dict().values():
        h2.update(t.detach().cpu().contiguous().numpy().tobytes())
    assert enc_sha == h2.hexdigest()
    meta = {
        **expected,
        "encoder_sha256": enc_sha,
        "shapes": {k: list(v.shape) for k, v in mm.items()},
        "manual_only": True,
    }
    write_metadata(cache, meta, meta_path.name)
    return cache, meta


def features_for(spec, cache, train_idx, pca_meta):
    """Materialize one candidate at a time. PCA fits training tokens only."""
    raw = [np.load(cache / f"{src}.npy", mmap_mode="r") for src in spec.sources]
    if not spec.capacity_controlled:
        return raw[0] if len(raw) == 1 else np.concatenate(raw, axis=1)
    dims = [256 // len(raw)] * len(raw)
    dims[-1] += 256 - sum(dims)
    parts = []
    for src, features, dim in zip(spec.sources, raw, dims):
        params = fit_pca(
            features, train_idx, out_dim=dim, seed=20261230 + len(src), max_tokens=50000
        )
        pp = cache / f"{spec.name}_{src}_pca.npz"
        save_pca(pp, params)
        parts.append(transform(features, params).astype("float16"))
        pca_meta[f"{spec.name}:{src}"] = {"out_dim": dim, "path": str(pp)}
    return np.concatenate(parts, axis=1)


class Probe(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.head = nn.Conv2d(c, 4, 1)

    def forward(self, x):
        return self.head(x)


def norm_stats(x, idx):
    a = np.asarray(x[idx], dtype="float32")
    mean = a.mean((0, 2, 3))
    std = a.std((0, 2, 3))
    return mean.astype("float32"), np.maximum(std, 1e-3).astype("float32")


def fg_dice(logits, y):
    p = logits.argmax(1)
    vals = []
    for c in LABELS:
        pc = p == c
        yc = y == c
        den = pc.sum((1, 2)) + yc.sum((1, 2))
        inter = (pc & yc).sum((1, 2))
        vals.append(
            torch.where(
                den > 0,
                2 * inter.float() / den.float(),
                torch.ones_like(den, dtype=torch.float32),
            )
        )
    return torch.stack(vals, 1).mean().item()


def validation_average(values, sizes, policy):
    if policy == "legacy_batch":
        return float(np.mean(values))
    if policy != "frame":
        raise ValueError("Unknown validation weighting")
    return float(np.average(values, weights=sizes))


def train_one(name, seed, feat, labels, rows, cfg, out, device, resume, cache=None):
    tr, va = split_indices(rows)
    run = Path(out) / name
    ck = run / "checkpoints"
    ck.mkdir(parents=True, exist_ok=True)
    bestp = ck / f"{name}_seed{seed}.pt"
    lastp = ck / f"{name}_seed{seed}_last.pt"
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    mean, std = norm_stats(feat, tr)
    model = Probe(feat.shape[1]).to(device)
    opt = torch.optim.Adam(
        model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"])
    )
    history = []
    best = -1.0
    stale = 0
    start = 1
    budget = int(cfg.get("epochs", 30))
    source = (cache or Path(out) / "cache") / "metadata.json"
    if source.exists():
        key = probe_key(cfg, source, name, seed, feat.shape)
    else:
        # Direct array API has no cache manifest.
        digests = [
            hashlib.sha256(np.ascontiguousarray(a)).hexdigest() for a in (feat, labels)
        ]
        key = probe_key(
            cfg,
            None,
            name,
            seed,
            [feat.shape, digests, [(r["patient_id"], r["split"]) for r in rows]],
        )
    q = probe_state(lastp, bestp, key, budget, resume, int(cfg.get("patience", 5)))
    selected = None
    if q:
        selected = q["selected"]
        model.load_state_dict(q["model"])
        opt.load_state_dict(q["optimizer"])
        mean = q["mean"]
        std = q["std"]
        history = q["history"]
        best = q["best"]
        stale = q["stale"]
        start = q["epoch"] + 1
        restore_rng(q["rng"])
        print(f"{name} seed={seed} resumed_from_epoch={start - 1}", flush=True)
    batch = int(cfg.get("batch_size", 64))
    labels_np = np.asarray(labels)
    for epoch in range(start, int(cfg.get("epochs", 30)) + 1):
        if stale >= int(cfg.get("patience", 5)):
            break
        model.train()
        order = np.array(tr)
        np.random.shuffle(order)
        loss_sum = 0.0
        count = 0
        for s in range(0, len(order), batch):
            ids = order[s : s + batch]
            x = torch.from_numpy(np.asarray(feat[ids], dtype="float32")).to(device)
            x = (
                x - torch.from_numpy(mean)[None, :, None, None].to(device)
            ) / torch.from_numpy(std)[None, :, None, None].to(device)
            y = torch.from_numpy(labels_np[ids].astype("int64")).to(device)
            logits = model(x)
            y = F.interpolate(y[:, None].float(), size=(32, 32), mode="nearest")[
                :, 0
            ].long()
            loss = F.cross_entropy(logits, y)
            assert torch.isfinite(loss)
            opt.zero_grad()
            loss.backward()
            assert all(
                p.grad is None or torch.isfinite(p.grad).all()
                for p in model.parameters()
            )
            opt.step()
            loss_sum += loss.item() * len(ids)
            count += len(ids)
        model.eval()
        vals = []
        vloss = []
        sizes = []
        with torch.inference_mode():
            for s in range(0, len(va), batch):
                ids = va[s : s + batch]
                sizes.append(len(ids))
                x = torch.from_numpy(np.asarray(feat[ids], dtype="float32")).to(device)
                x = (
                    x - torch.from_numpy(mean)[None, :, None, None].to(device)
                ) / torch.from_numpy(std)[None, :, None, None].to(device)
                y = torch.from_numpy(labels_np[ids].astype("int64")).to(device)
                z = model(x)
                yy = F.interpolate(y[:, None].float(), size=(32, 32), mode="nearest")[
                    :, 0
                ].long()
                vloss.append(F.cross_entropy(z, yy).item())
                vals.append(fg_dice(z, yy))
        policy = cfg.get("validation_weighting", "frame")
        score = validation_average(vals, sizes, policy)
        history.append(
            {
                "config": name,
                "seed": seed,
                "epoch": epoch,
                "train_loss": loss_sum / count,
                "validation_loss": validation_average(vloss, sizes, policy),
                "foreground_macro_dice": score,
            }
        )
        print(
            f"{name} seed={seed} epoch={epoch} foreground_macro_dice={score:.4f}",
            flush=True,
        )
        if score > best + float(cfg.get("min_delta", 1e-4)):
            best = score
            stale = 0
            selected = {
                "model": {k: v.detach().clone() for k, v in model.state_dict().items()},
                "mean": mean,
                "std": std,
                "best_epoch": epoch,
                "best_score": best,
                "config": name,
                "seed": seed,
            }
        else:
            stale += 1
        save_probe(
            lastp,
            bestp,
            key,
            budget,
            {
                "model": model.state_dict(),
                "optimizer": opt.state_dict(),
                "mean": mean,
                "std": std,
                "epoch": epoch,
                "best": best,
                "stale": stale,
                "history": history,
                "rng": capture_rng(),
                "config": name,
                "seed": seed,
            },
            selected,
        )
        write_csv(run / "learning_curves.csv", history)
        if stale >= int(cfg.get("patience", 5)):
            break
    finish(lastp.with_suffix(".complete.json"), key, lastp, bestp)
    return torch.load(bestp, map_location=device, weights_only=False), history


def evaluate(name, seed, payload, feat, labels, rows, va, device):
    model = Probe(feat.shape[1]).to(device)
    model.load_state_dict(payload["model"])
    model.eval()
    out = []
    for i in va:
        r = rows[int(i)]
        x = torch.from_numpy(np.asarray(feat[i : i + 1], dtype="float32")).to(device)
        x = (
            x - torch.from_numpy(payload["mean"])[None, :, None, None].to(device)
        ) / torch.from_numpy(payload["std"])[None, :, None, None].to(device)
        with torch.inference_mode():
            z = (
                F.interpolate(
                    model(x), (512, 512), mode="bilinear", align_corners=False
                )
                .argmax(1)[0]
                .cpu()
                .numpy()
                .astype("uint8")
            )
        gt = np.asarray(Image.open(io.BytesIO(r["mask"]["bytes"])).convert("L"))
        pred = np.asarray(
            Image.fromarray(z).resize(
                (gt.shape[1], gt.shape[0]), Image.Resampling.NEAREST
            )
        )
        m = metrics(
            pred,
            gt,
            (float(r["spacing_y"]), float(r["spacing_x"])),
            prepared=prepare_gt(gt, (float(r["spacing_y"]), float(r["spacing_x"]))),
        )
        m.update(
            {
                "config": name,
                "seed": seed,
                "patient_id": r["patient_id"],
                "view": r["view"],
                "phase": r["phase"],
            }
        )
        out.append(m)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--config",
        type=Path,
        default=Path("experiments/representation/complementarity_config_latest.json"),
    )
    ap.add_argument("--output-root", type=Path)
    ap.add_argument("--device", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument(
        "--validation-weighting", choices=["frame", "legacy_batch"], default="frame"
    )
    args = ap.parse_args()
    cfg = json.loads(args.config.read_text())
    out = Path(args.output_root or cfg["output_root"])
    device = args.device or cfg.get("device", "auto")
    device = "cuda" if device == "auto" and torch.cuda.is_available() else device
    rows = rows_from_camus(cfg["dataset_root"])
    cfg["validation_weighting"] = args.validation_weighting
    if device == "auto":
        device = "cpu"
    if args.smoke_test:
        out = out / "smoke"
        pts = (
            sorted({r["patient_id"] for r in rows if r["split"] == "train"})[:5]
            + sorted({r["patient_id"] for r in rows if r["split"] == "validation"})[:2]
        )
        rows = [r for r in rows if r["patient_id"] in pts]
        cfg.update(epochs=2, patience=2, batch_size=8)
    cache, cache_meta = pooled_cache(cfg, out, device, rows)
    tr, va = split_indices(rows)
    labels = np.load(cache / "labels512.npy", mmap_mode="r")
    pca_meta = {}
    all_hist = []
    all_metrics = []
    specs = [s for s in ALL_SPECS if s.name != "B1_fpn2_control"]
    for spec in specs:
        features = features_for(spec, cache, tr, pca_meta)
        for seed in SEEDS[:1] if args.smoke_test else SEEDS:
            payload, h = train_one(
                spec.name, seed, features, labels, rows, cfg, out, device, args.resume
            )
            all_hist.extend(h)
            all_metrics.extend(
                evaluate(spec.name, seed, payload, features, labels, rows, va, device)
            )
        del features
    # B1 is the capacity-controlled label for the exact A3 control and reuses
    # its checkpoint and predictions without a second training run.
    for r in list(all_metrics):
        if r["config"] == "A3_fpn2_native":
            q = dict(r)
            q["config"] = "B1_fpn2_control"
            all_metrics.append(q)
    write_csv(out / "learning_curves.csv", all_hist)
    write_csv(out / "frame_metrics.csv", all_metrics)
    (out / "run_metadata.json").write_text(
        json.dumps(
            {
                "checkpoint": cfg["checkpoint"],
                "checkpoint_sha256": sha256(cfg["checkpoint"]),
                "rows": len(rows),
                "train_patients": len(
                    {r["patient_id"] for r in rows if r["split"] == "train"}
                ),
                "validation_patients": len(
                    {r["patient_id"] for r in rows if r["split"] == "validation"}
                ),
                "seeds": list(SEEDS[:1] if args.smoke_test else SEEDS),
                "configs": [s.name for s in ALL_SPECS],
                "validation_weighting": args.validation_weighting,
                "unique_training_runs": 11 if args.smoke_test else 33,
                "pca": pca_meta,
                "device": device,
            },
            indent=2,
        )
    )
    print(
        json.dumps(
            {
                "output_root": str(out),
                "configs": len(specs) + 1,
                "unique_training_runs": 33 if not args.smoke_test else 11,
                "seeds": len(SEEDS[:1] if args.smoke_test else SEEDS),
                "frames": len(all_metrics),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
