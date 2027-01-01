#!/usr/bin/env python3
"""Evaluate CAMUS predictions under full, unprompted, and manual-endpoint protocols."""

from __future__ import annotations
import argparse
import csv
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage

LABELS = {"lv_endo": 1, "lv_epi": (1, 2), "la": 3}


def surface(m):
    return (
        m
        if not m.any()
        else m
        ^ ndimage.binary_erosion(
            m, structure=ndimage.generate_binary_structure(m.ndim, 1), border_value=0
        )
    )


def dice(p, t):
    p, t = p.astype(bool), t.astype(bool)
    d = p.sum() + t.sum()
    return 1.0 if d == 0 else float(2 * np.logical_and(p, t).sum() / d)


def nsd(p, t, spacing, tol=2.0):
    p, t = p.astype(bool), t.astype(bool)
    if not p.any() and not t.any():
        return 1.0
    if not p.any() or not t.any():
        return 0.0
    ps, ts = surface(p), surface(t)
    dt_t = ndimage.distance_transform_edt(~ts, sampling=spacing)
    dt_p = ndimage.distance_transform_edt(~ps, sampling=spacing)
    pd, td = dt_t[ps], dt_p[ts]
    return float(
        (np.count_nonzero(pd <= tol) + np.count_nonzero(td <= tol))
        / (len(pd) + len(td))
    )


def metrics(pred, gt, spacing):
    out = {}
    for name, labels in LABELS.items():
        labels = (labels,) if isinstance(labels, int) else labels
        p, t = np.isin(pred, labels), np.isin(gt, labels)
        out[f"{name}_dice"] = dice(p, t)
        out[f"{name}_nsd"] = nsd(p, t, spacing)
    return out


def keep(meta, protocol):
    f, ed, es = int(meta["frame_index"]), int(meta["ed_index"]), int(meta["es_index"])
    if protocol == "full":
        return True
    if protocol == "unprompted":
        return f != ed
    if protocol == "manual_endpoint":
        return f == es and meta["gt_manual"].lower() == "true"
    raise ValueError(protocol)


def summarize(rows, metrics_names):
    vids = sorted({r["video"] for r in rows})
    pats = sorted({r["patient_id"] for r in rows})
    print(f"frames={len(rows)} videos={len(vids)} patients={len(pats)}")
    for m in metrics_names:
        x = np.array([float(r[m]) for r in rows])
        v = np.array(
            [np.mean([float(r[m]) for r in rows if r["video"] == q]) for q in vids]
        )
        print(
            f"{m}: mean={x.mean():.6f} sd={x.std(ddof=1):.6f} median={np.median(x):.6f} iqr={np.percentile(x, 75) - np.percentile(x, 25):.6f} video_mean={v.mean():.6f}"
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prediction-root", type=Path, required=True)
    ap.add_argument(
        "--ground-truth-root", type=Path, default=Path("data/CAMUS_public_eval/masks")
    )
    ap.add_argument(
        "--index", type=Path, default=Path("data/CAMUS_public_eval/index.csv")
    )
    ap.add_argument(
        "--protocol", choices=["full", "unprompted", "manual_endpoint"], default="full"
    )
    ap.add_argument("--output-csv", type=Path, default=Path("camus_results.csv"))
    a = ap.parse_args()
    meta = {
        r["video"] + "/" + f"{int(r['frame_index']):05d}": r
        for r in csv.DictReader(a.index.open())
    }
    rows = []
    for vd in sorted(a.prediction_root.iterdir()):
        if not vd.is_dir():
            continue
        for pp in sorted(vd.glob("*.png")):
            m = meta.get(vd.name + "/" + pp.stem)
            gtpath = a.ground_truth_root / vd.name / pp.name
            if m is None or not gtpath.exists() or not keep(m, a.protocol):
                continue
            pred, gt = (
                np.asarray(Image.open(pp).convert("L")),
                np.asarray(Image.open(gtpath).convert("L")),
            )
            if pred.shape != gt.shape:
                raise ValueError(f"shape mismatch {pp}")
            row = {"video": vd.name, "patient_id": m["patient_id"], "frame": pp.stem}
            row.update(
                metrics(pred, gt, (float(m["spacing_y"]), float(m["spacing_x"])))
            )
            rows.append(row)
    if not rows:
        raise RuntimeError("No matching prediction and ground-truth masks found")
    with a.output_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summarize(rows, [k for k in rows[0] if k.endswith(("_dice", "_nsd"))])


if __name__ == "__main__":
    main()
