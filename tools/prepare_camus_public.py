#!/usr/bin/env python3
"""Materialize CAMUS test data with manual endpoints taking precedence."""

from __future__ import annotations
import argparse
import csv
import io
from pathlib import Path
import pyarrow.parquet as pq
from PIL import Image


def load_unique_rows(files):
    chosen = {}
    for path in files:
        for row in pq.read_table(path).to_pylist():
            key = (row["patient_id"], row["view"], int(row["frame_index"]))
            old = chosen.get(key)
            if old is None or (bool(row["gt_manual"]) and not bool(old["gt_manual"])):
                chosen[key] = row
    return [chosen[k] for k in sorted(chosen)]


def write_rows(rows, root):
    videos, masks = root / "videos", root / "masks"
    for row in rows:
        video = f"{row['patient_id']}_{row['view']}"
        frame = f"{int(row['frame_index']):05d}"
        (videos / video).mkdir(parents=True, exist_ok=True)
        (masks / video).mkdir(parents=True, exist_ok=True)
        (videos / video / f"{frame}.jpg").write_bytes(row["image"]["bytes"])
        Image.open(io.BytesIO(row["mask"]["bytes"])).convert("L").save(
            masks / video / f"{frame}.png"
        )
    fields = [
        "video",
        "patient_id",
        "view",
        "frame_index",
        "n_frames",
        "phase",
        "ed_index",
        "es_index",
        "gt_manual",
        "source",
        "cfg_phase_reliable",
        "spacing_x",
        "spacing_y",
    ]
    with (root / "index.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(
                {
                    "video": f"{r['patient_id']}_{r['view']}",
                    "patient_id": r["patient_id"],
                    "view": r["view"],
                    "frame_index": int(r["frame_index"]),
                    "n_frames": int(r["n_frames"]),
                    "phase": r["phase"] or "",
                    "ed_index": int(r["ed_index"]),
                    "es_index": int(r["es_index"]),
                    "gt_manual": bool(r["gt_manual"]),
                    "source": r["source"],
                    "cfg_phase_reliable": bool(r["cfg_phase_reliable"]),
                    "spacing_x": float(r["spacing_x"]),
                    "spacing_y": float(r["spacing_y"]),
                }
            )
    prompts = root / "prompts"
    prompts.mkdir(parents=True, exist_ok=True)
    for video in sorted(masks.iterdir()):
        if video.is_dir():
            out = prompts / video.name
            out.mkdir(parents=True, exist_ok=True)
            row = next(
                r
                for r in rows
                if f"{r['patient_id']}_{r['view']}" == video.name
                and int(r["frame_index"]) == int(r["ed_index"])
            )
            first = video / f"{int(row['ed_index']):05d}.png"
            (out / first.name).write_bytes(first.read_bytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", type=Path, default=Path("data/CAMUS"))
    ap.add_argument("--output-root", type=Path, default=Path("data/CAMUS_public_eval"))
    a = ap.parse_args()
    files = sorted((a.dataset_root / "half_sequence").glob("test-*.parquet"))
    rows = load_unique_rows(files)
    write_rows(rows, a.output_root)
    print(
        f"Wrote {len(rows)} unique frames for {len({(r['patient_id'], r['view']) for r in rows})} videos"
    )


if __name__ == "__main__":
    main()
