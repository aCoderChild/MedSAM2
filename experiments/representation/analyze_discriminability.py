#!/usr/bin/env python3
"""Frozen MedSAM2 anatomical token discriminability analysis.

The model is evaluated only on manually annotated ED/ES rows. Feature tokens are
sampled per frame and class with a fixed cap, then all reported inferential
summaries are aggregated at patient level. Train-patient class prototypes are
used for validation nearest-centroid and k-NN classification.
"""

from __future__ import annotations
import argparse
import csv
import hashlib
import io
import json
import math
import random
from collections import defaultdict
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
import torch
import torch.nn.functional as F
from scipy import ndimage
from sam2.build_sam import build_sam2

LABELS = {0: "background", 1: "lv_cavity", 2: "myocardium", 3: "left_atrium"}
MEAN = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
STD = torch.tensor([0.229, 0.224, 0.225])[:, None, None]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def image_tensor(data, res):
    im = Image.open(io.BytesIO(data)).convert("RGB")
    a = np.asarray(im.resize((res, res)))
    x = torch.from_numpy(a.copy()).permute(2, 0, 1).float() / 255
    return (x - MEAN) / STD, im


def intensity_tensor(data, res):
    im = Image.open(io.BytesIO(data)).convert("L")
    a = np.asarray(im.resize((res, res))).astype("float32") / 255
    return torch.from_numpy(a)


def mask_tensor(data, res):
    im = Image.open(io.BytesIO(data)).convert("L")
    a = np.asarray(im.resize((res, res), Image.Resampling.NEAREST), dtype=np.uint8)
    return torch.from_numpy(a.copy())


def load_rows(root):
    rows = []
    for split in ("train", "validation"):
        for p in sorted((Path(root) / "ed_es").glob(f"{split}-*.parquet")):
            rows.extend(pq.read_table(p).to_pylist())
    rows = [
        r
        for r in rows
        if r["gt_manual"] and r["source"] == "endpoint" and r["phase"] in ("ED", "ES")
    ]
    rows.sort(
        key=lambda r: (
            r["split"],
            r["patient_id"],
            r["view"],
            0 if r["phase"] == "ED" else 1,
        )
    )
    return rows


def select_rows(rows, cfg, smoke):
    if smoke:
        ids = set(cfg["smoke_patients"])
        return [r for r in rows if r["patient_id"] in ids]
    return rows


def extract_fpn(model, x):
    with torch.inference_mode():
        hiera = model.image_encoder.trunk(x)
        fpn_all, _ = model.image_encoder.neck(hiera)
        return (
            fpn_all[: -model.image_encoder.scalp]
            if model.image_encoder.scalp
            else fpn_all
        )


def token_grid(mask, res, h, w):
    one = F.one_hot(mask.long(), num_classes=4).permute(2, 0, 1).float()[None]
    prop = F.adaptive_avg_pool2d(one, (h, w))[0]
    purity, labels = prop.max(0)
    # A clean background token within one token of foreground is retained and flagged.
    fg = (labels > 0).numpy()
    bg = (labels == 0).numpy()
    hard = bg & ndimage.binary_dilation(fg, iterations=1)
    return prop, labels, purity, torch.from_numpy(hard)


def normalized(v):
    return F.normalize(v.float(), dim=1).numpy()


def cosine_pair_mean(x, y=None):
    if y is None:
        if len(x) < 2:
            return np.nan
        s = x.sum(0)
        return float((s @ s - len(x)) / (len(x) * (len(x) - 1)))
    return float((x.sum(0) @ y.sum(0)) / (len(x) * len(y)))


def sample_tokens(feat, labels, purity, hard, threshold, maxn, rng):
    out = {}
    for c in range(4):
        idx = torch.where((labels == c) & (purity >= threshold))[0]
        if len(idx) == 0:
            continue
        if len(idx) > maxn:
            idx = idx[torch.from_numpy(rng.choice(len(idx), maxn, replace=False))]
        x = normalized(feat[idx])
        hmask = hard.flatten()[idx].numpy().astype(bool)
        out[c] = {"x": x, "hard": int(hmask.sum()), "hard_x": x[hmask]}
    return out


def add_aggregate(store, split, patient, cls, x):
    d = store[split][patient].setdefault(
        cls, {"sum": np.zeros(x.shape[1], dtype="float64"), "count": 0, "tokens": []}
    )
    d["sum"] += x.sum(0)
    d["count"] += len(x)
    if split == "validation":
        d["tokens"].append(x.astype("float32"))


def aggregate_mean(d):
    m = d["sum"] / max(d["count"], 1)
    n = np.linalg.norm(m)
    return m / n if n > 0 else m


def pair_similarity_rows(store, spec, split):
    rows = []
    for patient, classes in store[split].items():
        means = {c: aggregate_mean(d) for c, d in classes.items() if d["count"]}
        for c in range(4):
            if c in classes and classes[c]["count"] > 1:
                d = classes[c]
                rows.append(
                    {
                        "split": split,
                        "patient_id": patient,
                        "representation": spec,
                        "metric": "intra_class_cosine",
                        "class_a": LABELS[c],
                        "class_b": LABELS[c],
                        "value": float(
                            (d["sum"] @ d["sum"] - d["count"])
                            / (d["count"] * (d["count"] - 1))
                        ),
                    }
                )
        for a in range(4):
            for b in range(a + 1, 4):
                if a in means and b in means:
                    rows.append(
                        {
                            "split": split,
                            "patient_id": patient,
                            "representation": spec,
                            "metric": "inter_class_cosine",
                            "class_a": LABELS[a],
                            "class_b": LABELS[b],
                            "value": float(means[a] @ means[b]),
                        }
                    )
        avail = [means[c] for c in means]
        if len(avail) > 1:
            for c in means:
                others = [means[o] for o in means if o != c]
                rows.append(
                    {
                        "split": split,
                        "patient_id": patient,
                        "representation": spec,
                        "metric": "cosine_separation",
                        "class_a": LABELS[c],
                        "class_b": "others",
                        "value": float(1 - np.mean([means[c] @ o for o in others])),
                    }
                )
    return rows


def baseline_tokens(image, mask, h, w):
    intensity = (
        F.adaptive_avg_pool2d(image[None, None], (h, w))[0, 0]
        .flatten()
        .numpy()[:, None]
    )
    yy, xx = np.mgrid[0:h, 0:w]
    coord = np.stack(
        [(xx / (w - 1) * 2 - 1).ravel(), (yy / (h - 1) * 2 - 1).ravel()], 1
    ).astype("float32")
    return {"intensity": intensity, "coordinates": coord}


def classify(val_tokens, train_proto, classifier, k):
    X = []
    Y = []
    for c, d in val_tokens.items():
        if d["tokens"]:
            x = np.concatenate(d["tokens"], 0)
            X.append(x)
            Y.extend([c] * len(x))
    if not X:
        return None
    X = np.concatenate(X)
    Y = np.asarray(Y)
    refs = np.stack([r["vector"] for r in train_proto])
    refy = np.asarray([r["class"] for r in train_proto])
    if classifier == "nearest_centroid":
        by = {
            c: np.mean([r["vector"] for r in train_proto if r["class"] == c], 0)
            for c in range(4)
            if any(r["class"] == c for r in train_proto)
        }
        keys = sorted(by)
        pred = np.array([keys[int(np.argmax([x @ by[c] for c in keys]))] for x in X])
    else:
        k = min(k, len(refs))
        pred = []
        for x in X:
            sims = refs @ x
            top = np.argsort(-sims)[:k]
            counts = np.bincount(refy[top], minlength=4)
            pred.append(int(np.argmax(counts)))
        pred = np.asarray(pred)
    recalls = []
    for c in range(4):
        idx = Y == c
        recalls.append(float((pred[idx] == c).mean()) if idx.any() else np.nan)
    return {
        "balanced_accuracy": float(np.nanmean(recalls)),
        "n_tokens": len(Y),
        "recalls": recalls,
    }


def write_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--config",
        type=Path,
        default=Path("experiments/representation/discriminability_config.json"),
    )
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--output-root", type=Path)
    a = ap.parse_args()
    cfg = json.loads(a.config.read_text())
    out = a.output_root or Path(cfg["output_root"])
    if a.smoke:
        out = Path(str(out).replace("discriminability_full", "discriminability_smoke"))
    out.mkdir(parents=True, exist_ok=True)
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    rows = select_rows(load_rows(cfg["dataset_root"]), cfg, a.smoke)
    if not rows:
        raise RuntimeError("No manual ED/ES rows selected")
    splits = {r["split"] for r in rows}
    if not a.smoke and not {"train", "validation"}.issubset(splits):
        raise RuntimeError("Full analysis requires train and validation rows")
    model = build_sam2(
        cfg["sam2_config"],
        cfg["checkpoint"],
        device=cfg.get("device", "cpu"),
        apply_postprocessing=False,
    )
    model.eval()
    model.requires_grad_(False)
    rng = np.random.default_rng(cfg["seed"])
    res = int(cfg["input_resolution"])
    threshold = float(cfg["purity_threshold"])
    maxn = int(cfg["max_tokens_per_frame_class"])
    specs = {
        f"fpn_level{i}_{mode}": (i, mode)
        for i in range(3)
        for mode in ("native", "matched32")
    }
    specs.update(
        {
            "intensity_native": ("intensity", "native"),
            "coordinates_native": ("coordinates", "native"),
            "intensity_matched32": ("intensity", "matched32"),
            "coordinates_matched32": ("coordinates", "matched32"),
        }
    )
    stores = {
        s: {"train": defaultdict(dict), "validation": defaultdict(dict)} for s in specs
    }
    coverage = []
    patient_similarity = []
    val_records = defaultdict(lambda: defaultdict(dict))
    hard_records = defaultdict(lambda: defaultdict(dict))
    all_classes = set()
    for ri, row in enumerate(rows):
        x, _ = image_tensor(row["image"]["bytes"], res)
        imggray = intensity_tensor(row["image"]["bytes"], res)
        mask = mask_tensor(row["mask"]["bytes"], res)
        x = x[None].to(cfg.get("device", "cpu"))
        fpn = extract_fpn(model, x)
        split = row["split"]
        patient = row["patient_id"]
        for s, (level, mode) in specs.items():
            if level == "intensity":
                feat = torch.stack([imggray, 1.0 - imggray])[None]
            elif level == "coordinates":
                feat = None
            else:
                feat = fpn[level].detach().cpu()
                if mode == "matched32":
                    feat = F.adaptive_avg_pool2d(
                        feat, (cfg["matched_grid"], cfg["matched_grid"])
                    )
            h, w = (
                (feat.shape[-2:])
                if feat is not None
                else (
                    cfg["matched_grid"] if mode == "matched32" else res // (2**0),
                    cfg["matched_grid"] if mode == "matched32" else res // (2**0),
                )
            )
            if level == "coordinates":
                yy, xx = np.mgrid[0:h, 0:w]
                feat = torch.from_numpy(
                    np.stack(
                        [
                            (xx / (w - 1) * 2 - 1).ravel(),
                            (yy / (h - 1) * 2 - 1).ravel(),
                        ],
                        1,
                    ).astype("float32")
                ).T.reshape(1, 2, h, w)
            prop, labels, purity, hard = token_grid(mask, res, h, w)
            flatfeat = feat[0].permute(1, 2, 0).reshape(-1, feat.shape[1])
            sampled = sample_tokens(
                flatfeat, labels.flatten(), purity.flatten(), hard, threshold, maxn, rng
            )
            # Coverage is frame-level and explicitly records discarded mixed tokens.
            for c in range(4):
                total = int((labels == c).sum())
                clean = int(((labels == c) & (purity >= threshold)).sum())
                mixed = int(((labels == c) & (purity < threshold)).sum())
                chosen = sampled.get(c, {}).get("x", np.zeros((0, feat.shape[1])))
                all_classes.add(c)
                coverage.append(
                    {
                        "split": split,
                        "patient_id": patient,
                        "view": row["view"],
                        "phase": row["phase"],
                        "representation": s,
                        "class": LABELS[c],
                        "total_tokens": total,
                        "clean_tokens": clean,
                        "mixed_tokens": mixed,
                        "sampled_tokens": len(chosen),
                        "mean_purity": float(purity[labels == c].mean())
                        if total
                        else np.nan,
                        "hard_background_sampled": sampled.get(c, {}).get("hard", 0)
                        if c == 0
                        else 0,
                    }
                )
                if len(chosen):
                    add_aggregate(stores[s], split, patient, c, chosen)
                    if split == "validation":
                        val_records[s][patient].setdefault(c, []).append(chosen)
                        if len(sampled[c].get("hard_x", [])):
                            hard_records[s][patient].setdefault(c, []).append(
                                sampled[c]["hard_x"]
                            )
        if (ri + 1) % 50 == 0:
            print(f"processed {ri + 1}/{len(rows)}")
    # Patient-level similarity and compact reference prototypes.
    for spec, store in stores.items():
        for split in ("train", "validation"):
            patient_similarity.extend(pair_similarity_rows(store, spec, split))
        refs = []
        for patient, classes in store["train"].items():
            for c, d in classes.items():
                if d["count"]:
                    refs.append(
                        {"patient_id": patient, "class": c, "vector": aggregate_mean(d)}
                    )
        for patient, classes in val_records[spec].items():
            toks = {c: {"tokens": v} for c, v in classes.items()}
            for clf in ("nearest_centroid", "knn"):
                result = classify(toks, refs, clf, int(cfg["knn_k"]))
                if result:
                    rec = {
                        "split": "validation",
                        "subset": "all",
                        "representation": spec,
                        "patient_id": patient,
                        "classifier": clf,
                        "balanced_accuracy": result["balanced_accuracy"],
                        "n_tokens": result["n_tokens"],
                    }
                    for c, v in enumerate(result["recalls"]):
                        rec[f"recall_{LABELS[c]}"] = v
                    rec["n_reference_patients"] = len({r["patient_id"] for r in refs})
                    write_csv(out / "classification_patient.csv", []) if False else None
                    # append through a temporary list below
                    classification_rows.append(rec)
        # Hard-background classification is reported separately as background recall.
        for patient, classes in hard_records[spec].items():
            toks = {c: {"tokens": v} for c, v in classes.items()}
            for clf in ("nearest_centroid", "knn"):
                result = classify(toks, refs, clf, int(cfg["knn_k"]))
                if result:
                    rec = {
                        "split": "validation",
                        "subset": "hard_background",
                        "representation": spec,
                        "patient_id": patient,
                        "classifier": clf,
                        "balanced_accuracy": result["recalls"][0],
                        "n_tokens": result["n_tokens"],
                        "n_reference_patients": len({r["patient_id"] for r in refs}),
                    }
                    for c, v in enumerate(result["recalls"]):
                        rec[f"recall_{LABELS[c]}"] = v
                    classification_rows.append(rec)
    # summaries
    write_csv(out / "coverage.csv", coverage)
    write_csv(out / "similarity_patient.csv", patient_similarity)
    write_csv(out / "classification_patient.csv", classification_rows)

    def summary(rows, keys, val="value"):
        groups = defaultdict(list)
        for r in rows:
            k = tuple(r[x] for x in keys)
            groups[k].append(float(r[val]))
        return [
            dict(
                zip(keys, k),
                mean=float(np.mean(v)),
                median=float(np.median(v)),
                iqr=float(np.percentile(v, 75) - np.percentile(v, 25)),
                n_patients=len(v),
            )
            for k, v in groups.items()
        ]

    write_csv(
        out / "similarity_summary.csv",
        summary(
            patient_similarity,
            ["split", "representation", "metric", "class_a", "class_b"],
        ),
    )
    write_csv(
        out / "classification_summary.csv",
        summary(
            classification_rows,
            ["split", "subset", "representation", "classifier"],
            "balanced_accuracy",
        ),
    )
    # Preserve representation and classifier for class-wise aggregation.
    class_rows = []
    for rep in sorted({r["representation"] for r in classification_rows}):
        for clf in sorted({r["classifier"] for r in classification_rows}):
            for subset in ("all", "hard_background"):
                selected = [
                    r
                    for r in classification_rows
                    if r["representation"] == rep
                    and r["classifier"] == clf
                    and r.get("subset") == subset
                ]
                for cls in range(4):
                    field = f"recall_{LABELS[cls]}"
                    vals = [
                        float(r[field])
                        for r in selected
                        if r.get(field) not in (None, "")
                        and not math.isnan(float(r[field]))
                    ]
                    if vals:
                        class_rows.append(
                            {
                                "split": "validation",
                                "subset": subset,
                                "representation": rep,
                                "classifier": clf,
                                "class": LABELS[cls],
                                "mean": float(np.mean(vals)),
                                "median": float(np.median(vals)),
                                "iqr": float(
                                    np.percentile(vals, 75) - np.percentile(vals, 25)
                                ),
                                "n_patients": len(vals),
                            }
                        )
    write_csv(out / "classification_class_summary.csv", class_rows)
    # Paired patient-level bootstrap CIs between representation specifications.
    paired = []
    grouped = defaultdict(dict)
    for r in classification_rows:
        if r.get("subset") == "all":
            grouped[(r["classifier"], r["patient_id"])][r["representation"]] = float(
                r["balanced_accuracy"]
            )
    reps = sorted({r["representation"] for r in classification_rows})
    rng_ci = np.random.default_rng(cfg["seed"])
    for clf in sorted({r["classifier"] for r in classification_rows}):
        for ia in range(len(reps)):
            for ib in range(ia + 1, len(reps)):
                diffs = [
                    d[reps[ib]] - d[reps[ia]]
                    for (cc, _), d in grouped.items()
                    if cc == clf and reps[ia] in d and reps[ib] in d
                ]
                if not diffs:
                    continue
                d = np.asarray(diffs)
                boots = np.asarray(
                    [
                        np.mean(rng_ci.choice(d, len(d), replace=True))
                        for _ in range(10000)
                    ]
                )
                paired.append(
                    {
                        "classifier": clf,
                        "representation_a": reps[ia],
                        "representation_b": reps[ib],
                        "n_patients": len(d),
                        "mean_difference_b_minus_a": float(d.mean()),
                        "median_difference": float(np.median(d)),
                        "ci95_low": float(np.percentile(boots, 2.5)),
                        "ci95_high": float(np.percentile(boots, 97.5)),
                    }
                )
    write_csv(out / "classification_paired_bootstrap.csv", paired)
    # Similarity heatmaps from validation patient class prototypes.
    import matplotlib.pyplot as plt

    for spec, store in stores.items():
        for split in ("train", "validation"):
            mat = np.full((4, 4), np.nan)
            prot = defaultdict(list)
            for patient, classes in store[split].items():
                for c, d in classes.items():
                    if d["count"]:
                        prot[c].append(aggregate_mean(d))
            for acls in range(4):
                for bcls in range(4):
                    if prot[acls] and prot[bcls]:
                        mat[acls, bcls] = np.mean(
                            [x @ y for x in prot[acls] for y in prot[bcls]]
                        )
            fig, ax = plt.subplots(figsize=(5, 4))
            im = ax.imshow(mat, vmin=-1, vmax=1, cmap="coolwarm")
            ax.set_xticks(
                range(4), [LABELS[i] for i in range(4)], rotation=35, ha="right"
            )
            ax.set_yticks(range(4), [LABELS[i] for i in range(4)])
            ax.set_title(f"{spec} {split}")
            fig.colorbar(im, ax=ax)
            fig.tight_layout()
            fig.savefig(out / f"similarity_{spec}_{split}.png", dpi=160)
            plt.close(fig)
    report = {
        "checkpoint": cfg["checkpoint"],
        "checkpoint_sha256": sha256(cfg["checkpoint"]),
        "manual_samples": len(rows),
        "patients": sorted({r["patient_id"] for r in rows}),
        "splits": sorted(splits),
        "smoke": a.smoke,
        "purity_threshold": threshold,
        "max_tokens_per_frame_class": maxn,
        "seed": cfg["seed"],
        "matched_grid": cfg["matched_grid"],
        "labels": LABELS,
        "notes": [
            "All summary metrics aggregate patient rows, not individual tokens.",
            "Mixed-label tokens are excluded from the main class analyses and recorded in coverage.csv.",
            "Hard background is flagged when a clean background token is adjacent to a foreground token on the token grid.",
        ],
    }
    (out / "analysis_metadata.json").write_text(json.dumps(report, indent=2))
    print(
        json.dumps(
            {
                "output_root": str(out),
                "samples": len(rows),
                "patients": len(report["patients"]),
                "specifications": len(specs),
                "classification_rows": len(classification_rows),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    classification_rows = []
    main()
