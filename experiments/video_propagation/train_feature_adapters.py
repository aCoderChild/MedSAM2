#!/usr/bin/env python3
"""Differentiable native ED-to-ES adapter training for Phase III.1.

The frozen SAM2 image encoder, memory attention, memory encoder and mask
decoder are used directly. Only the current-query adapter is trainable.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments" / "representation")]

import numpy as np
import torch
import torch.nn.functional as F

from experiments.common import run_state
from feature_adapters import build_adapter
from sam2.build_sam import build_sam2_video_predictor


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


from experiments.common.camus import (
    image_data,
    mask_data,
    load_sequences as load_sequences,
    legacy_training_frames,
)


def image_tensor(row, device):
    image, _ = image_data(row["image"]["bytes"], 512)
    return image.unsqueeze(0).to(device)


def mask_tensor(row, cls, device):
    mask, _ = mask_data(row["mask"]["bytes"], 512)
    return (mask == cls).float()[None, None].to(device)


def dice_bce_loss(logits, target):
    bce = F.binary_cross_entropy_with_logits(logits, target)
    prob = torch.sigmoid(logits)
    inter = (prob * target).flatten(1).sum(1)
    denom = prob.flatten(1).sum(1) + target.flatten(1).sum(1)
    dice = 1.0 - ((2 * inter + 1e-5) / (denom + 1e-5)).mean()
    return 0.5 * bce + 0.5 * dice


def frame_features(model, x):
    with torch.no_grad():
        features = model.forward_image(x)
    return model._prepare_backbone_features(features)[1:]


def detach_tree(value):
    if torch.is_tensor(value):
        return value.detach()
    if isinstance(value, dict):
        return {k: detach_tree(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(detach_tree(v) for v in value)
    return value


def sequence_loss(model, seq, ed, es, cls, device, amp_enabled=True):
    ordered = legacy_training_frames(seq, ed, es)
    amp = torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp_enabled)
    with amp:
        ed_feats = frame_features(model, image_tensor(ed, device))
        output_dict = {"cond_frame_outputs": {}, "non_cond_frame_outputs": {}}
        out0 = model.track_step(
            frame_idx=0,
            is_init_cond_frame=True,
            current_vision_feats=ed_feats[0],
            current_vision_pos_embeds=ed_feats[1],
            feat_sizes=ed_feats[2],
            point_inputs=None,
            mask_inputs=mask_tensor(ed, cls, device),
            output_dict=output_dict,
            num_frames=len(ordered),
            run_mem_encoder=True,
        )
        output_dict["cond_frame_outputs"][0] = detach_tree(out0)
        del ed_feats, out0
        out1 = None
        for t, row in enumerate(ordered[1:], start=1):
            ft = frame_features(model, image_tensor(row, device))
            out1 = model.track_step(
                frame_idx=t,
                is_init_cond_frame=False,
                current_vision_feats=ft[0],
                current_vision_pos_embeds=ft[1],
                feat_sizes=ft[2],
                point_inputs=None,
                mask_inputs=None,
                output_dict=output_dict,
                num_frames=len(ordered),
                run_mem_encoder=t < len(ordered) - 1,
            )
            del ft
            if t < len(ordered) - 1:
                output_dict["non_cond_frame_outputs"][t] = detach_tree(out1)
                del out1
        assert out1 is not None
        high_res_logits = out1["pred_masks_high_res"]
        return dice_bce_loss(
            high_res_logits[:, -1:].float(), mask_tensor(es, cls, device)
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/sam2.1_hiera_t512.yaml")
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument(
        "--sequence-root", type=Path, default=Path("data/CAMUS/half_sequence")
    )
    ap.add_argument("--output-root", type=Path, required=True)
    ap.add_argument(
        "--mode",
        choices=("M2_coarse", "M3_multiscale", "M3a_pre", "M4_white"),
        required=True,
    )
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--limit", type=int, default=5)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--whitening", type=Path)
    ap.add_argument("--stop-after", type=int)
    ap.add_argument("--verify-update", action="store_true")
    args = ap.parse_args()
    import time

    started = time.monotonic()
    set_seed(args.seed)
    device = torch.device(
        args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu"
    )
    model = build_sam2_video_predictor(
        args.config,
        str(args.checkpoint),
        device=device,
        mode="train",
        apply_postprocessing=False,
    )
    for p in model.parameters():
        p.requires_grad_(False)
    adapter = build_adapter(args.mode).to(device)
    if args.mode == "M4_white":
        fit = torch.load(args.whitening, map_location="cpu", weights_only=True)
        if (
            fit["split"] != "train"
            or fit["base"] != hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
        ):
            raise ValueError("Unverified whitening")
        adapter.center.copy_(fit["center"])
        adapter.transform.copy_(fit["transform"])
    model.set_query_adapter(adapter)
    model.train()

    def frozen_digest():
        digest = hashlib.sha256()
        for name, p in model.named_parameters():
            if not name.startswith("query_adapter."):
                assert not p.requires_grad
                digest.update(p.detach().cpu().numpy().tobytes())
        return digest.hexdigest()

    if args.verify_update:
        before = frozen_digest()
        init = [p.detach().clone() for p in adapter.parameters()]
    opt = torch.optim.AdamW(adapter.parameters(), lr=1e-4, weight_decay=1e-4)
    seqs = load_sequences(args.sequence_root)[: args.limit]
    if not seqs:
        raise RuntimeError("No ED-to-ES sequences found")
    args.output_root.mkdir(parents=True, exist_ok=True)
    progress = args.output_root / "progress.pt"
    signature = (
        args.mode,
        args.seed,
        args.epochs,
        args.config,
        args.no_amp,
        hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        [x[0] for x in seqs],
    )
    if args.mode == "M4_white":
        if len(fit["keys"]) != 400 or fit["keys"][: len(seqs)] != [x[0] for x in seqs]:
            raise ValueError("Whitening cohort mismatch")
        signature += (hashlib.sha256(args.whitening.read_bytes()).hexdigest(),)
    signature += (
        "legacy_first_index_v1",
        device.type,
        run_state.training_inputs(args.config, seqs),
    )
    run_key = run_state.signature(signature)
    last = args.output_root / "last.pt"
    marker = args.output_root / "complete.json"
    log = args.output_root / "training_history.json"
    if run_state.completed(marker, run_key, last, log):
        return
    history = []
    if last.exists():
        progress = last
    if progress.exists():
        state = torch.load(progress, weights_only=True, map_location="cpu")
        if state.get("signature") != signature:
            raise ValueError("Cannot resume a different run")
        history = state["history"]
        run_state.verify_steps(history, seqs, args.epochs)
        adapter.load_state_dict(state["adapter"])
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"])
    for epoch in range(args.epochs):
        for i, (key, seq, ed, es) in enumerate(seqs):
            if epoch * len(seqs) + i < len(history):
                continue
            opt.zero_grad(set_to_none=True)
            losses = []
            for cls in (1, 2, 3):
                loss = sequence_loss(
                    model,
                    seq,
                    ed,
                    es,
                    cls,
                    device,
                    amp_enabled=(device.type == "cuda" and not args.no_amp),
                )
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"non-finite loss at {key}, class={cls}")
                loss.backward()
                losses.append(float(loss.detach().cpu()))
                del loss

            loss_value = float(np.mean(losses))
            grad = float(
                sum(
                    (
                        p.grad.detach().abs().sum()
                        for p in adapter.parameters()
                        if p.grad is not None
                    ),
                    torch.zeros((), device=device),
                ).cpu()
            )
            if not np.isfinite(grad) or grad <= 0:
                raise RuntimeError("adapter received zero gradient")
            opt.step()
            if args.verify_update:
                assert before == frozen_digest()
                assert any(
                    not torch.equal(p, q) for p, q in zip(init, adapter.parameters())
                )
                assert all(torch.isfinite(p).all() for p in adapter.parameters())
            history.append(
                {
                    "epoch": epoch,
                    "index": i,
                    "patient_id": key[0],
                    "view": key[1],
                    "loss": loss_value,
                    "adapter_grad_l1": grad,
                    "gradient_policy": "detach_historical_memory_each_frame",
                }
            )
            if i == 0 or len(history) % 50 == 0 or i + 1 == len(seqs):
                print(
                    args.mode,
                    args.seed,
                    len(history),
                    "/",
                    len(seqs) * args.epochs,
                    history[-1],
                    flush=True,
                )
                run_state.save_state(
                    dict(
                        signature=signature,
                        adapter=adapter.state_dict(),
                        optimizer=opt.state_dict(),
                        history=history,
                        rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state()
                        if device.type == "cuda"
                        else None,
                    ),
                    progress,
                )
                seconds = time.monotonic() - started
                (args.output_root / "resources.json").write_text(
                    json.dumps(
                        dict(
                            mode=args.mode,
                            seed=args.seed,
                            steps=len(history),
                            seconds=seconds,
                            peak_bytes=torch.cuda.max_memory_allocated()
                            if device.type == "cuda"
                            else None,
                            trainable=sum(p.numel() for p in adapter.parameters()),
                        )
                    )
                )
                if (
                    args.stop_after
                    and len(history) >= args.stop_after
                    and len(history) < args.epochs * len(seqs)
                ):
                    return
    args.output_root.mkdir(parents=True, exist_ok=True)
    final = torch.load(progress, weights_only=True, map_location="cpu")
    if len(final["history"]) != args.epochs * len(seqs):
        raise ValueError("Incomplete final state")
    final.update(mode=args.mode, seed=args.seed, checkpoint_sha256=signature[5])
    run_state.save_state(final, last)
    log.write_text(json.dumps(history, indent=2))
    run_state.finish(marker, run_key, last, log)
    print(
        json.dumps(
            {
                "mode": args.mode,
                "seed": args.seed,
                "sequences": len(seqs),
                "history": len(history),
                "device": str(device),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
