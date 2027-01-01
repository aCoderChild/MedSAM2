#!/usr/bin/env python3
"""Train frozen single-scale dense linear probes on MedSAM2 FPN features."""

from __future__ import annotations
import argparse
import csv
import hashlib
import io
import json
import random
from collections import defaultdict
from pathlib import Path
import sys

if str(Path(__file__).resolve().parents[2]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from sam2.build_sam import build_sam2

REPO = Path(__file__).resolve().parents[2]
from experiments.common.camus import (
    rows_from_camus,
    image_data,
    gray_data,
    mask_data,
    split_indices,
    MEAN as MEAN,
    STD as STD,
)
from experiments.common.metrics import (
    LABELS as LABELS,
    METRIC_CLASSES as METRIC_CLASSES,
    metrics,
    prepare_gt,
)
from experiments.common.feature_cache import (
    digest as sha256,
    frozen_pyramid,
    manifest,
    validate_cache,
    write_metadata,
    array_valid,
)


def encoder_digest(model):
    h = hashlib.sha256()
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    for tensor in model.image_encoder.state_dict().values():
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def build_cache(cfg, out, device, rows=None):
    cache = out / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    rows = rows if rows is not None else rows_from_camus(cfg["dataset_root"])
    n = len(rows)
    res = int(cfg["input_resolution"])
    classification = cfg.get("level2_only", False)
    shapes = {
        "fpn_level0": (n, 256, 128, 128),
        "fpn_level1": (n, 256, 64, 64),
        "fpn_level2": (n, 256, 32, 32),
        "labels512": (n, res, res),
        "coordinates32": (n, 2, 32, 32),
        "intensity32": (n, 2, 32, 32),
    }
    if classification:
        shapes = {k: shapes[k] for k in ("fpn_level2", "labels512")}
    if cfg.get("cache_features"):
        keep = set(cfg["cache_features"]) | {"labels512"}
        shapes = {k: v for k, v in shapes.items() if k in keep}
    expected = manifest(cfg, rows, shapes)
    expected.update(
        level2_only=classification, cache_features=cfg.get("cache_features")
    )
    if (
        not cfg.get("rebuild")
        and validate_cache(cache, expected)
        and (cache / "rows.csv").is_file()
    ):
        return rows, cache
    if (cache / "cache_metadata.json").exists() and not cfg.get("rebuild"):
        raise ValueError(
            "Stale dense cache. Use a fresh output root or explicitly rebuild."
        )
    (cache / "cache_metadata.json").unlink(missing_ok=True)
    for derived in cache.glob("fpn_level*_matched32.npy"):
        derived.unlink()
    model = build_sam2(
        cfg["sam2_config"], cfg["checkpoint"], device=device, apply_postprocessing=False
    )
    model.eval()
    model.requires_grad_(False)
    before = encoder_digest(model)
    mm = {
        k: np.lib.format.open_memmap(
            cache / f"{k}.npy",
            mode="w+",
            dtype="float16" if k not in ("labels512",) else "uint8",
            shape=shape,
        )
        for k, shape in shapes.items()
    }
    with (cache / "rows.csv").open("w", newline="") as f:
        fields = [
            "index",
            "split",
            "patient_id",
            "view",
            "phase",
            "frame_index",
            "original_height",
            "original_width",
            "spacing_x",
            "spacing_y",
        ]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for i, r in enumerate(rows):
            x, im = image_data(r["image"]["bytes"], res)
            gray, _ = gray_data(r["image"]["bytes"], res)
            mask, origmask = mask_data(r["mask"]["bytes"], res)
            with torch.inference_mode():
                _, fpn = frozen_pyramid(model, x[None].to(device))
            assert im.size == origmask.size and set(np.unique(mask.numpy())) == {
                0,
                1,
                2,
                3,
            }
            expected["fpn_shapes"] = [list(t.shape) for t in fpn]
            assert expected["fpn_shapes"] == [[1, 256, g, g] for g in (128, 64, 32)]
            for level, tensor in enumerate(fpn):
                key = f"fpn_level{level}"
                if key in mm:
                    values = tensor.half().cpu().numpy()[0]
                    assert np.isfinite(values).all()
                    mm[key][i] = values
            mm["labels512"][i] = mask.numpy()
            if "coordinates32" in mm:
                yy, xx = np.mgrid[0:32, 0:32]
                mm["coordinates32"][i] = np.stack(
                    [(xx / 31 * 2 - 1), (yy / 31 * 2 - 1)]
                ).astype("float16")
            if "intensity32" in mm:
                g = F.adaptive_avg_pool2d(gray[None, None], (32, 32))[0, 0].numpy()
                mm["intensity32"][i] = np.stack([g, 1 - g]).astype("float16")
            w.writerow(
                {
                    "index": i,
                    "split": r["split"],
                    "patient_id": r["patient_id"],
                    "view": r["view"],
                    "phase": r["phase"],
                    "frame_index": r["frame_index"],
                    "original_height": im.height,
                    "original_width": im.width,
                    "spacing_x": r["spacing_x"],
                    "spacing_y": r["spacing_y"],
                }
            )
            if (i + 1) % 50 == 0:
                print(f"cached {i + 1}/{n}")
    for a in mm.values():
        a.flush()
    assert before == encoder_digest(model)
    expected["encoder_sha256"] = before
    write_metadata(cache, expected)
    return rows, cache


def load_mem(cache, name):
    return np.load(cache / f"{name}.npy", mmap_mode="r")


def compute_norm(feat, idx):
    s = np.zeros(feat.shape[1], dtype=np.float64)
    ss = np.zeros(feat.shape[1], dtype=np.float64)
    count = 0
    for i in idx:
        x = np.asarray(feat[i], dtype="float32")
        s += x.mean((1, 2))
        ss += (x * x).mean((1, 2))
        count += 1
    mean = s / count
    std = np.sqrt(np.maximum(ss / count - mean * mean, 1e-6))
    return mean.astype("float32"), std.astype("float32")


class Probe(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.head = nn.Conv2d(channels, 4, 1)

    def forward(self, x):
        return self.head(x)


def validation_foreground_macro_dice(
    model, feat, labels, idx, mean, std, device, batch
):
    model.eval()
    scores = []
    with torch.inference_mode():
        for start in range(0, len(idx), batch):
            ids = idx[start : start + batch]
            x = torch.from_numpy(np.asarray(feat[ids], dtype="float32")).to(device)
            x = (
                x - torch.from_numpy(mean)[None, :, None, None].to(device)
            ) / torch.from_numpy(std)[None, :, None, None].to(device)
            pred = model(x).argmax(1)
            y = torch.from_numpy(np.asarray(labels[ids], dtype="int64")).to(device)
            y = F.interpolate(y[:, None].float(), size=pred.shape[-2:], mode="nearest")[
                :, 0
            ].long()
            per = []
            for cls in (1, 2, 3):
                p = pred == cls
                t = y == cls
                den = p.sum((1, 2)) + t.sum((1, 2))
                inter = (p & t).sum((1, 2))
                per.append(
                    torch.where(
                        den > 0,
                        2 * inter.float() / den.float(),
                        torch.ones_like(den, dtype=torch.float32),
                    )
                )
            scores.append(torch.stack(per, 1).mean(1).cpu().numpy())
    return float(np.concatenate(scores).mean())


from experiments.common.run_state import (
    probe_key,
    probe_state,
    save_probe,
    finish,
    completed,
)


def train_probe(
    cfg, cache, rows, name, feature_name, grid, seed, out, device, resume=False
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    train_idx, val_idx = split_indices(
        rows, cfg.get("_smoke_train_patients"), cfg.get("_smoke_val_patients")
    )
    feat = load_mem(cache, feature_name)
    labels = load_mem(cache, "labels512")
    channels = feat.shape[1]
    mean, std = compute_norm(feat, train_idx)
    model = Probe(channels).to(device)
    opt = torch.optim.Adam(
        model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"])
    )
    history = []
    batch = int(cfg["batch_size"])

    def run(indices, training):
        if training:
            model.train()
        else:
            model.eval()
        total = 0.0
        n = 0
        order = np.array(indices)
        if training:
            np.random.shuffle(order)
        for start in range(0, len(order), batch):
            ids = order[start : start + batch]
            x = torch.from_numpy(np.asarray(feat[ids], dtype="float32")).to(device)
            x = (
                x - torch.from_numpy(mean)[None, :, None, None].to(device)
            ) / torch.from_numpy(std)[None, :, None, None].to(device)
            y = torch.from_numpy(np.asarray(labels[ids], dtype="int64")).to(device)
            logits = model(x)
            y = F.interpolate(
                y[:, None].float(), size=logits.shape[-2:], mode="nearest"
            )[:, 0].long()
            loss = F.cross_entropy(logits, y)
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite CE")
            if training:
                opt.zero_grad()
                loss.backward()
                opt.step()
            total += loss.detach().item() * len(ids)
            n += len(ids)
        return total / n

    best = -np.inf
    best_epoch = 0
    stale = 0
    start_epoch = 1
    patience = int(cfg.get("patience", 5))
    last_path = out / "checkpoints" / f"{name}_seed{seed}_last.pt"
    best_path = out / "checkpoints" / f"{name}_seed{seed}.pt"
    key = probe_key(
        cfg, cache / "cache_metadata.json", name, seed, [feature_name, grid]
    )
    last = probe_state(
        last_path,
        best_path,
        key,
        int(cfg["epochs"]),
        resume,
        int(cfg.get("patience", 5)),
    )
    selected = None
    if last:
        selected = last["selected"]
        model.load_state_dict(last["state_dict"])
        opt.load_state_dict(last["optimizer"])
        mean = last["mean"]
        std = last["std"]
        history = last.get("history", [])
        best = last.get("best", -np.inf)
        best_epoch = last.get("best_epoch", 0)
        stale = last.get("stale", 0)
        start_epoch = last.get("epoch", 0) + 1
        np.random.set_state(last["numpy_rng"])
        assert (
            last["feature"] == feature_name
            and last["seed"] == seed
            and last.get("identity") == cfg.get("identity")
        )
        print(f"{name} seed={seed} resumed_from_epoch={start_epoch - 1}")
    for epoch in range(start_epoch, int(cfg["epochs"]) + 1):
        if stale >= patience:
            break
        tr = run(train_idx, True)
        va = run(val_idx, False)
        score = validation_foreground_macro_dice(
            model, feat, labels, val_idx, mean, std, device, batch
        )
        history.append(
            {
                "probe": name,
                "seed": seed,
                "epoch": epoch,
                "train_loss": tr,
                "validation_loss": va,
                "validation_foreground_macro_dice": score,
            }
        )
        print(
            f"{name} seed={seed} epoch={epoch} train={tr:.4f} val={va:.4f} foreground_macro_dice={score:.4f}"
        )
        if score > best + float(cfg.get("min_delta", 1e-4)):
            best = score
            best_epoch = epoch
            stale = 0
            selected = {
                "state_dict": {
                    k: v.detach().clone() for k, v in model.state_dict().items()
                },
                "mean": mean,
                "std": std,
                "feature": feature_name,
                "grid": grid,
                "seed": seed,
                "best_epoch": best_epoch,
                "best_validation_foreground_macro_dice": best,
            }
        else:
            stale += 1
        save_probe(
            last_path,
            best_path,
            key,
            int(cfg["epochs"]),
            {
                "state_dict": model.state_dict(),
                "optimizer": opt.state_dict(),
                "mean": mean,
                "std": std,
                "feature": feature_name,
                "grid": grid,
                "seed": seed,
                "epoch": epoch,
                "best": best,
                "best_epoch": best_epoch,
                "stale": stale,
                "history": history,
                "numpy_rng": np.random.get_state(),
                "identity": cfg.get("identity"),
            },
            selected,
        )
        write_csv(out / "learning_curves.csv", history)
        if stale >= patience:
            print(
                f"{name} seed={seed} early_stop epoch={epoch} best_epoch={best_epoch} best_foreground_macro_dice={best:.4f}"
            )
            break
    finish(last_path.with_suffix(".complete.json"), key, last_path, best_path)
    payload = torch.load(
        out / "checkpoints" / f"{name}_seed{seed}.pt",
        map_location=device,
        weights_only=False,
    )
    model.load_state_dict(payload["state_dict"])
    return model, mean, std, history, val_idx


def evaluate_probe(
    model,
    mean,
    std,
    cache,
    rows,
    val_idx,
    name,
    feature_name,
    grid,
    out,
    device,
    gt_cache,
):
    feat = load_mem(cache, feature_name)
    records = []
    model.eval()
    for i in val_idx:
        x = torch.from_numpy(np.asarray(feat[i], dtype="float32"))[None].to(device)
        x = (
            x - torch.from_numpy(mean)[None, :, None, None].to(device)
        ) / torch.from_numpy(std)[None, :, None, None].to(device)
        with torch.inference_mode():
            logits = (
                F.interpolate(
                    model(x), size=(512, 512), mode="bilinear", align_corners=False
                )[0]
                .cpu()
                .numpy()
            )
        pred512 = logits.argmax(0).astype("uint8")
        row = rows[int(i)]
        orig = Image.open(io.BytesIO(row["mask"]["bytes"])).convert("L")
        gt = np.asarray(orig)
        oh, ow = gt.shape
        pred = np.asarray(
            Image.fromarray(pred512).resize((ow, oh), Image.Resampling.NEAREST)
        )
        m = metrics(
            pred,
            gt,
            (float(row["spacing_y"]), float(row["spacing_x"])),
            prepared=gt_cache[int(i)],
        )
        rec = {
            "probe": name,
            "seed": int(name.split("seed")[-1]) if "seed" in name else -1,
            "patient_id": row["patient_id"],
            "view": row["view"],
            "phase": row["phase"],
            "split": row["split"],
            "original_height": oh,
            "original_width": ow,
        }
        rec.update(m)
        records.append(rec)
        if int(i) == int(val_idx[0]) or (int(i) - int(val_idx[0])) % 20 == 0:
            pass
    return records


def summarize(rows, keys):
    groups = defaultdict(list)
    for r in rows:
        v = float(r["value"])
        if np.isfinite(v):
            groups[tuple(r[k] for k in keys)].append(v)
    return [
        dict(
            zip(keys, k),
            mean=float(np.mean(v)),
            median=float(np.median(v)),
            sd=float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
            iqr=float(np.percentile(v, 75) - np.percentile(v, 25)),
            n=len(v),
        )
        for k, v in groups.items()
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--config",
        type=Path,
        default=Path("experiments/representation/linear_probe_config.json"),
    )
    ap.add_argument("--rebuild-cache", action="store_true")
    ap.add_argument("--reuse-checkpoints", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--train-only", action="store_true")
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--spec")
    ap.add_argument("--device")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--patience", type=int)
    ap.add_argument("--output-root", type=Path)
    a = ap.parse_args()
    cfg = json.loads(a.config.read_text())
    if a.device:
        cfg["device"] = a.device
    if a.epochs is not None:
        cfg["epochs"] = a.epochs
    if a.patience is not None:
        cfg["patience"] = a.patience
    if a.output_root is not None:
        cfg["output_root"] = str(a.output_root)
    all_rows = rows_from_camus(cfg["dataset_root"])
    if a.smoke_test:
        cfg["output_root"] = str(Path(cfg["output_root"]) / "smoke")
        cfg["seeds"] = cfg["seeds"][:1]
        cfg["epochs"] = 2
        cfg["patience"] = 2
        cfg["_smoke_train_patients"] = sorted(
            {r["patient_id"] for r in all_rows if r["split"] == "train"}
        )[:5]
        cfg["_smoke_val_patients"] = sorted(
            {r["patient_id"] for r in all_rows if r["split"] == "validation"}
        )[:2]
        selected = set(cfg["_smoke_train_patients"]) | set(cfg["_smoke_val_patients"])
        all_rows = [r for r in all_rows if r["patient_id"] in selected]
    if a.spec:
        source_map = {
            "fpn_level0_native": "fpn_level0",
            "fpn_level1_native": "fpn_level1",
            "fpn_level2_native": "fpn_level2",
            "fpn_level0_matched32": "fpn_level0",
            "fpn_level1_matched32": "fpn_level1",
            "coordinates_matched32": "coordinates32",
            "intensity_matched32": "intensity32",
        }
        if a.spec not in source_map:
            raise ValueError(f"unknown probe specification: {a.spec}")
        cfg["cache_features"] = [source_map[a.spec]]
    out = Path(cfg["output_root"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "checkpoints").mkdir(exist_ok=True)
    (out / "qualitative").mkdir(exist_ok=True)
    requested = cfg.get("device", "cpu")
    device = (
        ("cuda" if torch.cuda.is_available() else "cpu")
        if requested == "auto"
        else requested
    )
    cfg["rebuild"] = a.rebuild_cache
    rows, cache = build_cache(cfg, out, device, all_rows)
    train_idx, val_idx = split_indices(rows)
    gt_cache = (
        {}
        if a.train_only
        else {
            int(i): prepare_gt(
                np.asarray(
                    Image.open(io.BytesIO(rows[int(i)]["mask"]["bytes"])).convert("L")
                ),
                (float(rows[int(i)]["spacing_y"]), float(rows[int(i)]["spacing_x"])),
            )
            for i in val_idx
        }
    )
    histories = []
    results = []
    specs = [
        ("fpn_level0_native", "fpn_level0", 128),
        ("fpn_level1_native", "fpn_level1", 64),
        ("fpn_level2_native", "fpn_level2", 32),
        ("fpn_level0_matched32", "fpn_level0", 32),
        ("fpn_level1_matched32", "fpn_level1", 32),
        ("coordinates_matched32", "coordinates32", 32),
        ("intensity_matched32", "intensity32", 32),
    ]
    if a.smoke_test:
        specs = specs[:1]
    if a.spec:
        specs = [s for s in specs if s[0] == a.spec]
        if not specs:
            raise ValueError(f"unknown probe specification: {a.spec}")
        source = specs[0][1].replace("_matched32", "")
        cfg["cache_features"] = [source] if source.startswith("fpn_") else [source]
    for name, feature, grid in specs:
        # Pool native FPN maps once into cache for matched specs.
        if name.endswith("matched32") and feature.startswith("fpn_"):
            src = load_mem(cache, feature)
            path = cache / f"{feature}_matched32.npy"
            if not array_valid(path, (len(rows), 256, 32, 32), "float16"):
                mm = np.lib.format.open_memmap(
                    path.with_suffix(".tmp"),
                    mode="w+",
                    dtype="float16",
                    shape=(len(rows), 256, 32, 32),
                )
                for i in range(len(rows)):
                    mm[i] = (
                        F.adaptive_avg_pool2d(
                            torch.from_numpy(np.asarray(src[i], dtype="float32"))[None],
                            (32, 32),
                        )[0]
                        .numpy()
                        .astype("float16")
                    )
                mm.flush()
                path.with_suffix(".tmp").replace(path)
            feature = f"{feature}_matched32"
        for seed in cfg["seeds"]:
            if a.reuse_checkpoints:
                last = out / "checkpoints" / f"{name}_seed{seed}_last.pt"
                best = out / "checkpoints" / f"{name}_seed{seed}.pt"
                key = probe_key(
                    cfg, cache / "cache_metadata.json", name, seed, [feature, grid]
                )
                if not completed(last.with_suffix(".complete.json"), key, last, best):
                    raise ValueError("No completed run to reuse")
            model, mean, std, hist, _ = train_probe(
                cfg,
                cache,
                rows,
                name,
                feature,
                grid,
                int(seed),
                out,
                device,
                resume=a.resume,
            )
            histories.extend(hist)
            if not a.train_only:
                results.extend(
                    evaluate_probe(
                        model,
                        mean,
                        std,
                        cache,
                        rows,
                        val_idx,
                        f"{name}_seed{seed}",
                        feature,
                        grid,
                        out,
                        device,
                        gt_cache,
                    )
                )
    # Write metrics and summaries.
    write_csv(out / "learning_curves.csv", histories)
    if a.train_only:
        print(
            json.dumps(
                {
                    "output_root": str(out),
                    "trained_checkpoints": len(specs) * len(cfg["seeds"]),
                    "train_only": True,
                },
                indent=2,
            )
        )
        return write_csv(out / "patient_metrics.csv", results)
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
    write_csv(out / "patient_metrics.csv", results)
    write_csv(out / "metrics_long.csv", long)
    write_csv(out / "metric_summary.csv", summarize(long, ["probe", "metric"]))
    # ED/ES and A2C/A4C summaries.
    write_csv(
        out / "metric_by_phase_view.csv",
        summarize(long, ["probe", "metric", "phase", "view"]),
    )
    # Paired patient bootstrap for probe comparisons on patient means.
    patient = defaultdict(list)
    for r in results:
        for m in metric_names:
            patient[(r["probe"], r["patient_id"], m)].append(float(r[m]))
    pm = {(p, pat, m): np.mean(v) for (p, pat, m), v in patient.items()}
    probes = sorted({r["probe"] for r in results})
    paired = []
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    for m in metric_names:
        for ia in range(len(probes)):
            for ib in range(ia + 1, len(probes)):
                diffs = []
                for pat in {k[1] for k in pm if k[2] == m}:
                    if (probes[ia], pat, m) in pm and (probes[ib], pat, m) in pm:
                        diffs.append(
                            pm[(probes[ib], pat, m)] - pm[(probes[ia], pat, m)]
                        )
                if len(diffs) < 10:
                    continue
                d = np.asarray(diffs)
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
    write_csv(out / "paired_bootstrap.csv", paired)
    # Qualitative figures: validation examples with image, GT, prediction, and foreground error.
    if not a.spec:
        import matplotlib.pyplot as plt

        chosen = []
        for r in results:
            if (
                r["probe"] == "fpn_level2_native_seed" + str(cfg["seeds"][0])
                and r["patient_id"] not in chosen
            ):
                chosen.append(r["patient_id"])
        qpayload = torch.load(
            out / "checkpoints" / f"fpn_level2_native_seed{cfg['seeds'][0]}.pt",
            map_location=device,
            weights_only=False,
        )
        qmodel = Probe(256).to(device)
        qmodel.load_state_dict(qpayload["state_dict"])
        qmodel.eval()
        qfeat = load_mem(cache, "fpn_level2")
        for pat in chosen[:8]:
            idx = next(
                i
                for i, x in enumerate(rows)
                if x["patient_id"] == pat and x["split"] == "validation"
            )
            row = rows[idx]
            im = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")
            gt = np.asarray(Image.open(io.BytesIO(row["mask"]["bytes"])).convert("L"))
            qx = torch.from_numpy(np.asarray(qfeat[idx], dtype="float32"))[None].to(
                device
            )
            qx = (
                qx - torch.from_numpy(qpayload["mean"])[None, :, None, None].to(device)
            ) / torch.from_numpy(qpayload["std"])[None, :, None, None].to(device)
            with torch.inference_mode():
                qpred = (
                    F.interpolate(
                        qmodel(qx),
                        size=(512, 512),
                        mode="bilinear",
                        align_corners=False,
                    )[0]
                    .argmax(0)
                    .cpu()
                    .numpy()
                    .astype("uint8")
                )
            pred = np.asarray(
                Image.fromarray(qpred).resize(
                    (gt.shape[1], gt.shape[0]), Image.Resampling.NEAREST
                )
            )
            fig, axs = plt.subplots(1, 4, figsize=(12, 3))
            axs[0].imshow(im)
            axs[0].set_title(f"{pat} {row['view']} {row['phase']}")
            axs[1].imshow(gt, vmin=0, vmax=3, cmap="tab10")
            axs[1].set_title("ground truth")
            axs[2].imshow(pred, vmin=0, vmax=3, cmap="tab10")
            axs[2].set_title("prediction")
            error = (pred > 0) != (gt > 0)
            axs[3].imshow(error, cmap="Reds")
            axs[3].set_title("foreground error")
            [ax.axis("off") for ax in axs]
            fig.tight_layout()
            fig.savefig(
                out / "qualitative" / f"{pat}_{row['view']}_{row['phase']}.png", dpi=150
            )
            plt.close(fig)
    metadata = {
        "checkpoint": cfg["checkpoint"],
        "checkpoint_sha256": sha256(cfg["checkpoint"]),
        "train_patients": len({r["patient_id"] for r in rows if r["split"] == "train"}),
        "validation_patients": len(
            {r["patient_id"] for r in rows if r["split"] == "validation"}
        ),
        "manual_samples": len(rows),
        "seeds": cfg["seeds"],
        "epochs": cfg["epochs"],
        "patience": cfg.get("patience", 5),
        "lr": cfg["lr"],
        "weight_decay": cfg["weight_decay"],
        "class_weighting": "none",
        "loss": "multiclass_cross_entropy",
        "early_stopping_metric": "foreground-only macro Dice over labels 1,2,3",
        "metric_spacing": "row spacing_y, spacing_x",
        "boundary_tolerance_mm": 2.0,
        "notes": [
            "No prompts, memory attention, or mask decoder predictions used.",
            "All probes are independent single 1x1 convolutions.",
            "Patient-level summaries average ED/ES and views within patient before bootstrap comparisons.",
        ],
    }
    (out / "analysis_metadata.json").write_text(json.dumps(metadata, indent=2))
    print(
        json.dumps(
            {
                "output_root": str(out),
                "results": len(results),
                "probes": len(specs),
                "seeds": len(cfg["seeds"]),
            },
            indent=2,
        )
    )


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
