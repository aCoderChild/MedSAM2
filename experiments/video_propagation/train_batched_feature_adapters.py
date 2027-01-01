#!/usr/bin/env python3
"""Differentiable native ED-to-ES adapter training for Phase III.1.

The frozen SAM2 image encoder, memory attention, memory encoder and mask
decoder are used directly. Only the current-query adapter is trainable.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from train_feature_adapters import (
    set_seed,
    frame_features,
    image_tensor,
    legacy_training_frames,
    mask_tensor,
    load_sequences,
    dice_bce_loss,
    build_adapter,
    build_sam2_video_predictor,
)


def sequence_loss(model, seq, ed, es, device, amp_enabled=True):
    """One frozen encoder call per frame, independent native memory per object."""
    frames = legacy_training_frames(seq, ed, es)
    memory = {"cond_frame_outputs": {}, "non_cond_frame_outputs": {}}

    def masks(row):
        return torch.cat([mask_tensor(row, c, device) for c in (1, 2, 3)])

    for t, row in enumerate(frames):
        final = t == len(frames) - 1
        # A new autocast scope per step prevents cached no-grad weight casts
        # from being used for the differentiable ES forward.
        with (
            torch.set_grad_enabled(final and torch.is_grad_enabled()),
            torch.autocast(
                device_type=device.type, dtype=torch.float16, enabled=amp_enabled
            ),
        ):
            feats, pos, sizes = frame_features(model, image_tensor(row, device))
            result = model.track_step(
                frame_idx=t,
                is_init_cond_frame=t == 0,
                current_vision_feats=[x.expand(-1, 3, -1) for x in feats],
                current_vision_pos_embeds=[x.expand(-1, 3, -1) for x in pos],
                feat_sizes=sizes,
                point_inputs=None,
                mask_inputs=masks(ed) if t == 0 else None,
                output_dict=memory,
                num_frames=len(frames),
                run_mem_encoder=not final,
            )
        if final:
            logits = result["pred_masks_high_res"].float()
            target = masks(es)
            if logits.shape != target.shape:
                raise ValueError((logits.shape, target.shape))
            return dice_bce_loss(logits, target)
        bank = "cond_frame_outputs" if t == 0 else "non_cond_frame_outputs"
        memory[bank][t] = {
            k: result[k] for k in ("obj_ptr", "maskmem_features", "maskmem_pos_enc")
        }


from experiments.common import run_state


def save_progress(path, state):
    run_state.save_state(state, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/sam2.1_hiera_t512.yaml")
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument(
        "--sequence-root", type=Path, default=Path("data/CAMUS/half_sequence")
    )
    ap.add_argument("--output-root", type=Path, required=True)
    ap.add_argument("--mode", choices=("M2_coarse", "M3_multiscale"), required=True)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--limit", type=int, default=5)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-amp", action="store_true")
    args = ap.parse_args()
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
    model.set_query_adapter(adapter)
    model.eval()
    adapter.train()
    opt = torch.optim.AdamW(adapter.parameters(), lr=1e-4, weight_decay=1e-4)
    seqs = load_sequences(args.sequence_root)[: args.limit]
    if not seqs:
        raise RuntimeError("No ED-to-ES sequences found")
    import time

    output = args.output_root
    output.mkdir(parents=True, exist_ok=True)
    last = output / "last.pt"
    spec = dict(
        mode=args.mode,
        seed=args.seed,
        epochs=args.epochs,
        checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        sequences=[key for key, *_ in seqs],
        config=args.config,
        amp=device.type == "cuda" and not args.no_amp,
        protocol="batched_pilot_v1",
        inputs=run_state.training_inputs(args.config, seqs),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=spec["amp"], init_scale=1024)
    marker = output / "complete.json"
    key = run_state.signature(spec)
    log = output / "training_history.json"
    if run_state.completed(marker, key, last, log):
        return
    history = []
    if last.exists():
        saved = torch.load(last, map_location="cpu", weights_only=True)
        if saved.get("spec") != spec:
            raise ValueError(
                "Incompatible checkpoint. Select a separate output directory."
            )
        adapter.load_state_dict(saved["adapter"])
        opt.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        history = saved["history"]
        run_state.verify_steps(history, seqs, args.epochs)
        torch.set_rng_state(saved["rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(saved["cuda_rng"], device)
    total = len(seqs) * args.epochs
    start = len(history)
    started = time.monotonic()
    for step in range(start, total):
        epoch, i = divmod(step, len(seqs))
        key, seq, ed, es = seqs[i]
        opt.zero_grad(set_to_none=True)
        loss = sequence_loss(model, seq, ed, es, device, spec["amp"])
        # Original backward accumulated three losses without dividing by 3.
        scaler.scale(loss * 3).backward()
        scaler.unscale_(opt)
        grad = sum(
            p.grad.abs().sum() for p in adapter.parameters() if p.grad is not None
        )
        value, norm = torch.stack([loss.detach(), grad]).tolist()
        if not np.isfinite([value, norm]).all() or norm <= 0:
            raise FloatingPointError((key, value, norm))
        scaler.step(opt)
        scaler.update()
        history.append(
            dict(
                epoch=epoch,
                index=i,
                patient_id=key[0],
                view=key[1],
                loss=value,
                adapter_grad_l1=norm,
                gradient_policy="ES_only",
            )
        )
        done = step + 1
        if done % 50 == 0 or i + 1 == len(seqs):
            seconds = time.monotonic() - started
            save_progress(
                last,
                dict(
                    spec=spec,
                    adapter=adapter.state_dict(),
                    optimizer=opt.state_dict(),
                    scaler=scaler.state_dict(),
                    history=history,
                    rng=torch.get_rng_state(),
                    cuda_rng=(
                        torch.cuda.get_rng_state(device)
                        if device.type == "cuda"
                        else None
                    ),
                    complete=done == total,
                    mode=args.mode,
                    seed=args.seed,
                ),
            )
            print(
                args.mode,
                args.seed,
                done,
                total,
                "steps/s",
                round((done - start) / seconds, 3),
                "ETA min",
                round(seconds * (total - done) / (done - start) / 60, 1),
                "peak MiB",
                (
                    torch.cuda.max_memory_allocated(device) // 2**20
                    if device.type == "cuda"
                    else 0
                ),
                flush=True,
            )
    if len(history) != total:
        raise ValueError("Incomplete training")
    log.write_text(json.dumps(history))
    run_state.finish(marker, key, last, log)
    print(args.mode, args.seed, "complete", len(history), flush=True)


if __name__ == "__main__":
    main()
