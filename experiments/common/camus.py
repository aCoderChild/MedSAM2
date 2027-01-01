"""CAMUS manual endpoints and historical cine sequences, train and validation only."""

from pathlib import Path
import io
import torch
import numpy as np
from PIL import Image
import pyarrow.parquet as pq


def read_split(root, split):
    if split not in {"train", "validation"}:
        raise ValueError("Reserved or unknown split")
    return [
        row
        for path in sorted(Path(root).glob(f"{split}-*.parquet"))
        for row in pq.read_table(path).to_pylist()
    ]


MEAN = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
STD = torch.tensor([0.229, 0.224, 0.225])[:, None, None]


def rows_from_camus(root):
    rows = []
    for split in ("train", "validation"):
        rows.extend(read_split(Path(root) / "ed_es", split))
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
    split_indices(rows)
    return rows


def image_data(data, res):
    im = Image.open(io.BytesIO(data)).convert("RGB")
    arr = np.asarray(im.resize((res, res)))
    x = torch.from_numpy(arr.copy()).permute(2, 0, 1).float() / 255
    return (x - MEAN) / STD, im


def gray_data(data, res):
    im = Image.open(io.BytesIO(data)).convert("L")
    arr = np.asarray(im.resize((res, res))).astype("float32") / 255
    return torch.from_numpy(arr.copy()), im


def mask_data(data, res):
    im = Image.open(io.BytesIO(data)).convert("L")
    arr = np.asarray(im.resize((res, res), Image.Resampling.NEAREST), dtype=np.uint8)
    return torch.from_numpy(arr.copy()), im


def split_indices(rows, train_patients=None, val_patients=None):
    train = (
        {r["patient_id"] for r in rows if r["split"] == "train"}
        if train_patients is None
        else set(train_patients)
    )
    val = (
        {r["patient_id"] for r in rows if r["split"] == "validation"}
        if val_patients is None
        else set(val_patients)
    )
    if train & val or {r["patient_id"] for r in rows if r["split"] == "train"} & {
        r["patient_id"] for r in rows if r["split"] == "validation"
    }:
        raise ValueError("Patient leakage across splits")
    return np.array(
        [
            i
            for i, r in enumerate(rows)
            if r["split"] == "train" and r["patient_id"] in train
        ]
    ), np.array(
        [
            i
            for i, r in enumerate(rows)
            if r["split"] == "validation" and r["patient_id"] in val
        ]
    )


def load_sequences(root: Path, split: str = "train"):
    rows = read_split(root, split)
    groups = {}
    for row in rows:
        groups.setdefault((row["patient_id"], row["view"]), []).append(row)
    out = []
    for key, seq in sorted(groups.items()):
        seq.sort(key=lambda r: int(r["frame_index"]))
        ed = [r for r in seq if r.get("gt_manual") and r.get("phase") == "ED"]
        es = [r for r in seq if r.get("gt_manual") and r.get("phase") == "ES"]
        if ed and es and ed[0]["mask"]["bytes"] and es[0]["mask"]["bytes"]:
            out.append((key, seq, ed[0], es[0]))
    return out


def legacy_training_frames(seq, ed, es):
    """legacy_first_index_v1 includes repeated endpoints by design."""
    ordered = sorted(seq, key=lambda row: int(row["frame_index"]))
    indices = [row["frame_index"] for row in ordered]
    start, end = indices.index(ed["frame_index"]), indices.index(es["frame_index"])
    if start == end:
        raise ValueError("ED and ES coincide")
    frames = ordered[start : end + 1] if start < end else ordered[end : start + 1][::-1]
    frames[0] = ed
    return frames
