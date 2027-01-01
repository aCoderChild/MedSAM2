"""CAMUS scores with physical distances in (row, column) millimeters."""

import numpy as np
from scipy import ndimage

FOREGROUND = ["lv_cavity", "myocardium", "left_atrium"]


def foreground_macro_dice(scores):
    return float(np.mean([scores[c + "_dice"] for c in FOREGROUND]))


def decode_objects(logits):
    """Resolve overlaps by the historical LV, myocardium, LA priority."""
    masks = (logits[:, 0] > 0).cpu().numpy()
    if len(masks) != 3:
        raise ValueError("Expected three objects")
    pred = np.zeros(masks.shape[1:], np.uint8)
    for c, mask in enumerate(masks, 1):
        pred[mask & (pred == 0)] = c
    return pred


LABELS = {0: "background", 1: "lv_cavity", 2: "myocardium", 3: "left_atrium"}
METRIC_CLASSES = {
    "background": 0,
    "lv_cavity": 1,
    "myocardium": 2,
    "left_atrium": 3,
    "lv_epi": ("lv_cavity", "myocardium"),
}


def prepare_gt(gt, spacing, tol=2.0):
    out = {}
    for name, cls in METRIC_CLASSES.items():
        t = np.isin(gt, [1, 2]) if isinstance(cls, tuple) else gt == cls
        st = t ^ ndimage.binary_erosion(
            t, structure=ndimage.generate_binary_structure(2, 1), border_value=0
        )
        out[name] = (t, st, ndimage.distance_transform_edt(~st, sampling=spacing))
    fg = gt > 0
    out["_hard"] = (~fg, ndimage.distance_transform_edt(~fg, sampling=spacing) <= tol)
    return out


def metrics(pred, gt, spacing, tol=2.0, prepared=None):
    out = {}
    for name, cls in METRIC_CLASSES.items():
        if isinstance(cls, tuple):
            p = np.isin(pred, [1, 2])
            t = np.isin(gt, [1, 2])
        else:
            p = pred == cls
            t = gt == cls
        if prepared is not None:
            t, st, dt_t = prepared[name]
        den = p.sum() + t.sum()
        out[f"{name}_dice"] = (
            1.0 if den == 0 else float(2 * np.logical_and(p, t).sum() / den)
        )
        if not p.any() and not t.any():
            out[f"{name}_nsd"] = 1.0
            out[f"{name}_boundary_f1"] = 1.0
            out[f"{name}_hd95"] = 0.0
            continue
        if not p.any() or not t.any():
            out[f"{name}_nsd"] = 0.0
            out[f"{name}_boundary_f1"] = 0.0
            out[f"{name}_hd95"] = np.nan
            continue
        sp = p ^ ndimage.binary_erosion(
            p, structure=ndimage.generate_binary_structure(2, 1), border_value=0
        )
        if prepared is None:
            st = t ^ ndimage.binary_erosion(
                t, structure=ndimage.generate_binary_structure(2, 1), border_value=0
            )
            dt_t = ndimage.distance_transform_edt(~st, sampling=spacing)
        dt_p = ndimage.distance_transform_edt(~sp, sampling=spacing)
        pd, td = dt_t[sp], dt_p[st]
        out[f"{name}_nsd"] = float(
            (np.count_nonzero(pd <= tol) + np.count_nonzero(td <= tol))
            / (len(pd) + len(td))
        )
        prec = float(np.mean(pd <= tol))
        rec = float(np.mean(td <= tol))
        out[f"{name}_boundary_f1"] = (
            0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)
        )
        out[f"{name}_hd95"] = float(max(np.percentile(pd, 95), np.percentile(td, 95)))
    if prepared is None:
        fg = gt > 0
        bg = ~fg
        dist = ndimage.distance_transform_edt(~fg, sampling=spacing)
        band = bg & (dist <= tol)
    else:
        bg, bandmask = prepared["_hard"]
        band = bg & bandmask
    out["hard_background_fpr"] = (
        float(np.mean((pred[band] > 0))) if band.any() else np.nan
    )
    out["foreground_macro_dice"] = foreground_macro_dice(out)
    # Keep historical five-label columns for archived consumers.
    out["macro_dice"] = float(np.mean([out[f"{n}_dice"] for n in METRIC_CLASSES]))
    out["macro_nsd"] = float(np.mean([out[f"{n}_nsd"] for n in METRIC_CLASSES]))
    return out
