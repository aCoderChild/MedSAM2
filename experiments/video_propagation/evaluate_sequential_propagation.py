#!/usr/bin/env python3
"""True native MedSAM2 sequential ED-to-ES propagation using half_sequence frames."""

from __future__ import annotations
import argparse
import io
import json
import sys
import tempfile
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments/representation")]
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from PIL import Image
from run_linear_probe import metrics, prepare_gt
from sam2.build_sam import build_sam2_video_predictor
from feature_adapters import build_adapter

from experiments.common.camus import read_split


def load_rows(root):
    return read_split(root, "validation")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/sam2.1_hiera_t512.yaml")
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument(
        "--sequence-root", type=Path, default=Path("data/CAMUS/half_sequence")
    )
    ap.add_argument("--endpoint-root", type=Path, default=Path("data/CAMUS/ed_es"))
    ap.add_argument("--output-root", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument(
        "--adapter-mode",
        default="M0_native",
        choices=["M0_native", "M1_identity", "M2_coarse", "M3_multiscale"],
    )
    ap.add_argument("--adapter-checkpoint", type=Path, default=None)
    a = ap.parse_args()
    seq = load_rows(a.sequence_root)
    ends = []
    for f in sorted(a.endpoint_root.glob("validation-*.parquet")):
        ends.extend(pq.read_table(f).to_pylist())
    endpoint = {
        (r["patient_id"], r["view"], r["phase"]): r
        for r in ends
        if r["gt_manual"] and r["source"] == "endpoint"
    }
    groups = {}
    for r in seq:
        groups.setdefault((r["patient_id"], r["view"]), []).append(r)
    pairs = []
    for key, frames in sorted(groups.items()):
        frames.sort(key=lambda r: r["frame_index"])
        ed = endpoint.get((*key, "ED"))
        es = endpoint.get((*key, "ES"))
        if ed and es:
            pairs.append((key, frames, ed, es))
    if a.limit:
        pairs = pairs[: a.limit]
    model = build_sam2_video_predictor(
        a.config,
        str(a.checkpoint),
        device=a.device,
        mode="eval",
        apply_postprocessing=False,
    )
    if a.adapter_mode != "M0_native":
        adapter = build_adapter(a.adapter_mode).to(a.device)
        if a.adapter_checkpoint:
            adapter.load_state_dict(
                torch.load(a.adapter_checkpoint, map_location=a.device)["adapter"]
            )
        model.set_query_adapter(adapter)
    model.eval()
    logs = []

    def summary(x):
        if torch.is_tensor(x):
            return {
                "shape": list(x.shape),
                "norm": float(x.detach().float().norm().cpu()),
                "mean": float(x.detach().float().mean().cpu()),
                "std": float(x.detach().float().std().cpu()),
                "min": float(x.detach().float().min().cpu()),
                "max": float(x.detach().float().max().cpu()),
            }
        if isinstance(x, (list, tuple)):
            return [summary(v) for v in x]
        if isinstance(x, dict):
            return {str(k): summary(v) for k, v in x.items()}
        return type(x).__name__

    def hook(name):
        def fn(module, args, kwargs, out):
            logs.append(
                {
                    "module": name,
                    "args": summary(args),
                    "kwargs": summary(kwargs),
                    "output": summary(out),
                }
            )

        return fn

    hs = [
        model.memory_attention.register_forward_hook(
            hook("memory_attention"), with_kwargs=True
        ),
        model.memory_encoder.register_forward_hook(
            hook("memory_encoder"), with_kwargs=True
        ),
        model.sam_mask_decoder.register_forward_hook(
            hook("mask_decoder"), with_kwargs=True
        ),
    ]
    out = []
    try:
        for n, ((pid, view), frames, ed, es) in enumerate(pairs):
            with tempfile.TemporaryDirectory(prefix="medsam2-seq-") as td:
                td = Path(td)
                for j, r in enumerate(frames):
                    Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB").save(
                        td / f"{j:05d}.jpg"
                    )
                state = model.init_state(
                    str(td), offload_video_to_cpu=True, offload_state_to_cpu=True
                )
                ed_idx = next(
                    i
                    for i, r in enumerate(frames)
                    if r["frame_index"] == ed["frame_index"]
                )
                es_idx = next(
                    i
                    for i, r in enumerate(frames)
                    if r["frame_index"] == es["frame_index"]
                )
                mask = np.asarray(
                    Image.open(io.BytesIO(ed["mask"]["bytes"])).convert("L")
                )
                for cls in (1, 2, 3):
                    model.add_new_mask(state, ed_idx, cls, mask == cls)
                pred_es = None
                for fi, obj_ids, masks in model.propagate_in_video(
                    state,
                    start_frame_idx=ed_idx,
                    max_frame_num_to_track=es_idx - ed_idx + 1,
                ):
                    if fi == es_idx:
                        pred_es = np.asarray(masks.detach().float().cpu())[:, 0] > 0
                if pred_es is None:
                    raise RuntimeError(
                        f"No prediction for {pid} {view} ES index {es_idx}"
                    )
                pred = np.zeros(pred_es.shape[-2:], dtype=np.uint8)
                for j, cls in enumerate(obj_ids):
                    pred[(pred_es[j]) & (pred == 0)] = int(cls)
                gt = np.asarray(
                    Image.open(io.BytesIO(es["mask"]["bytes"])).convert("L")
                )
                spacing = (float(es["spacing_y"]), float(es["spacing_x"]))
                m = metrics(pred, gt, spacing, prepared=prepare_gt(gt, spacing))
                m.update(
                    {
                        "protocol": "N1_sequential",
                        "patient_id": pid,
                        "view": view,
                        "n_frames": len(frames),
                        "ed_frame_index": ed_idx,
                        "es_frame_index": es_idx,
                    }
                )
                out.append(m)
            if (n + 1) % 10 == 0:
                print(f"completed {n + 1}/{len(pairs)}", flush=True)
    finally:
        for h in hs:
            h.remove()
    a.output_root.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(out).to_csv(a.output_root / "frame_metrics.csv", index=False)
    pd.DataFrame(out).groupby("patient_id").mean(
        numeric_only=True
    ).reset_index().to_csv(a.output_root / "patient_metrics.csv", index=False)
    meta = {
        "protocol": "N1_sequential",
        "adapter_mode": a.adapter_mode,
        "pairs": len(pairs),
        "patients": len({x[0][0] for x in pairs}),
        "intermediate_frames_used": True,
        "sequence_root": str(a.sequence_root),
        "ed_mask_conditioning": True,
        "es_mask_used_as_input": False,
        "checkpoint_sha256": hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),
    }
    (a.output_root / "metadata.json").write_text(json.dumps(meta, indent=2))
    pd.DataFrame(logs).to_json(
        a.output_root / "runtime_hooks.jsonl", orient="records", lines=True
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
