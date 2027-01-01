#!/usr/bin/env python3
"""Frozen native MedSAM2 ED->ES propagation on endpoint CAMUS rows."""

from __future__ import annotations
import argparse
import io
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments/representation"))
import numpy as np
import pandas as pd
import torch
from PIL import Image
from run_linear_probe import rows_from_camus, metrics, prepare_gt
from sam2.build_sam import build_sam2_video_predictor
from feature_adapters import build_adapter

METRICS = [
    "lv_cavity_dice",
    "myocardium_dice",
    "left_atrium_dice",
    "lv_epi_dice",
    "hard_background_fpr",
    "macro_dice",
    "macro_nsd",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--config", type=str, default="configs/sam2.1_hiera_tiny_finetune512.yaml"
    )
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--dataset-root", type=Path, default=Path("data/CAMUS"))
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
    rows = rows_from_camus(str(a.dataset_root))
    by = {(r["patient_id"], r["view"], r["phase"]): r for r in rows}
    pairs = []
    for p in sorted({r["patient_id"] for r in rows if r["split"] == "validation"}):
        for v in ("2CH", "4CH"):
            if (p, v, "ED") in by and (p, v, "ES") in by:
                pairs.append((p, v, by[p, v, "ED"], by[p, v, "ES"]))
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

    def hook(name):
        def fn(module, inp, out):
            def shape_norm(x):
                if torch.is_tensor(x):
                    return {
                        "shape": list(x.shape),
                        "norm": float(x.detach().float().norm().cpu()),
                        "mean": float(x.detach().float().mean().cpu()),
                        "std": float(x.detach().float().std().cpu()),
                    }
                return type(x).__name__

            logs.append(
                {
                    "module": name,
                    "input": [shape_norm(x) for x in inp if torch.is_tensor(x)],
                    "output": shape_norm(out),
                }
            )

        return fn

    handles = [
        model.memory_attention.register_forward_hook(hook("memory_attention")),
        model.memory_encoder.register_forward_hook(hook("memory_encoder")),
        model.sam_mask_decoder.register_forward_hook(hook("mask_decoder")),
    ]
    out = []
    try:
        for n, (pid, view, ed, es) in enumerate(pairs):
            with tempfile.TemporaryDirectory(prefix="medsam2-native-") as td:
                td = Path(td)
                Image.open(io.BytesIO(ed["image"]["bytes"])).convert("RGB").save(
                    td / "00000.jpg"
                )
                Image.open(io.BytesIO(es["image"]["bytes"])).convert("RGB").save(
                    td / "00001.jpg"
                )
                state = model.init_state(
                    str(td), offload_video_to_cpu=True, offload_state_to_cpu=True
                )
                # Three non-overlapping anatomical objects from the manually annotated ED mask.
                edmask = np.asarray(
                    Image.open(io.BytesIO(ed["mask"]["bytes"])).convert("L")
                )
                for cls in (1, 2, 3):
                    model.add_new_mask(state, 0, cls, edmask == cls)
                pred_es = None
                for frame_idx, obj_ids, masks in model.propagate_in_video(
                    state, start_frame_idx=0, max_frame_num_to_track=2
                ):
                    if frame_idx == 1:
                        pred_es = np.asarray(masks.detach().float().cpu())[:, 0] > 0
                if pred_es is None:
                    raise RuntimeError("No ES prediction returned")
                pred = np.zeros(pred_es.shape[-2:], dtype=np.uint8)
                # Resolve overlaps deterministically by class order, retaining lower class id first.
                for j, cls in enumerate(obj_ids):
                    pred[(pred_es[j]) & (pred == 0)] = int(cls)
                gt = np.asarray(
                    Image.open(io.BytesIO(es["mask"]["bytes"])).convert("L")
                )
                spacing = (float(es["spacing_y"]), float(es["spacing_x"]))
                mm = metrics(pred, gt, spacing, prepared=prepare_gt(gt, spacing))
                mm.update(
                    {
                        "protocol": "N2_endpoint_only",
                        "patient_id": pid,
                        "view": view,
                        "source_phase": "ED",
                        "target_phase": "ES",
                    }
                )
                out.append(mm)
            if (n + 1) % 10 == 0:
                print(f"completed {n + 1}/{len(pairs)}", flush=True)
    finally:
        for h in handles:
            h.remove()
    a.output_root.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(out).to_csv(a.output_root / "frame_metrics.csv", index=False)
    patient = pd.DataFrame(out).groupby("patient_id")[METRICS].mean().reset_index()
    patient.to_csv(a.output_root / "patient_metrics.csv", index=False)
    meta = {
        "protocol": "N2_endpoint_only",
        "adapter_mode": a.adapter_mode,
        "pairs": len(pairs),
        "patients": len({x[0] for x in pairs}),
        "views": len(pairs),
        "checkpoint": str(a.checkpoint),
        "checkpoint_sha256": None,
        "frozen_parameters": True,
        "ed_mask_conditioning": True,
        "es_mask_used_as_input": False,
        "intermediate_frames_available": False,
        "note": "Current CAMUS endpoint snapshot contains ED and ES rows only. N1 sequential intermediate-frame propagation is not identifiable from this snapshot.",
    }
    (a.output_root / "metadata.json").write_text(json.dumps(meta, indent=2))
    pd.DataFrame(logs).to_json(
        a.output_root / "runtime_hooks.jsonl", orient="records", lines=True
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
