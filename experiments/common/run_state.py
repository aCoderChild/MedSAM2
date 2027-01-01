"""Atomic checkpoints and explicit completion for trusted local research runs."""

import hashlib
import json
import torch
from experiments.common.feature_cache import digest


def signature(*parts):
    return hashlib.sha256(
        json.dumps(parts, sort_keys=True, default=str).encode()
    ).hexdigest()


def save_state(state, path):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def finish(marker, key, *paths):
    data = dict(signature=key, files={p.name: digest(p) for p in paths})
    tmp = marker.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(marker)


def completed(marker, key, *paths):
    if not marker.exists():
        return False
    data = json.loads(marker.read_text())
    if data.get("signature") != key or data.get("files") != {
        p.name: digest(p) for p in paths
    }:
        raise ValueError(f"Stale or corrupt completed run at {marker}")
    return True


def probe_key(cfg, cache_file, name, seed, feature):
    settings = {
        k: cfg.get(k)
        for k in (
            "lr",
            "weight_decay",
            "batch_size",
            "patience",
            "min_delta",
            "identity",
            "validation_weighting",
            "_smoke_train_patients",
            "_smoke_val_patients",
        )
    }
    return signature(
        "probe_v2",
        name,
        seed,
        feature,
        settings,
        digest(cache_file) if cache_file is not None else None,
    )


def probe_state(last, best, key, epochs, resume, patience):
    """Allow an explicit budget extension for the two-stage reference smoke test."""
    marker = last.with_suffix(".complete.json")
    if epochs < 1:
        raise ValueError("Invalid training budget")
    done = completed(marker, key, last, best)
    if not last.exists():
        if best.exists():
            raise ValueError("Orphan best checkpoint")
        return None
    state = torch.load(last, map_location="cpu", weights_only=False)
    if (
        state.get("run_key") != key
        or state["epoch"] != len(state["history"])
        or state["epoch"] > epochs
    ):
        raise ValueError(
            "Incompatible training state. Preserve historical files and use their original runner."
        )
    if not 1 <= state["epoch"] <= state["budget"] or state["budget"] > epochs:
        raise ValueError("Invalid checkpoint budget")
    if done and state["epoch"] != state["budget"] and state["stale"] < patience:
        raise ValueError("Premature completion marker")
    if not done and not resume:
        raise ValueError("Interrupted training requires --resume")
    if done and state["budget"] != epochs:
        if not resume or state["budget"] > epochs:
            raise ValueError("Explicit resume required for budget extension")
        marker.unlink()
    if not done:
        save_state(state["selected"], best)
    return state


def save_probe(last, best, key, budget, state, selected):
    import math

    if not all(
        math.isfinite(value)
        for value in state["history"][-1].values()
        if isinstance(value, float)
    ):
        raise ValueError("Non-finite probe metric")
    # Persist the best snapshot with the optimizer before publishing it separately.
    save_state(dict(state, run_key=key, budget=budget, selected=selected), last)
    if selected["best_epoch"] == state["epoch"]:
        save_state(selected, best)


def training_inputs(config, sequences):
    from experiments.common.feature_cache import config_digest, input_digest

    h = hashlib.sha256()
    for key, rows, ed, es in sequences:
        h.update(
            signature(
                key,
                [
                    (
                        r["frame_index"],
                        r.get("source"),
                        r.get("phase"),
                        r.get("gt_manual"),
                    )
                    for r in rows
                ],
                input_digest(rows),
            ).encode()
        )
    return config_digest(config), h.hexdigest()


def verify_steps(history, sequences, epochs):
    if not history or len(history) > len(sequences) * epochs:
        raise ValueError("Invalid training step count")
    for step, row in enumerate(history):
        epoch, index = divmod(step, len(sequences))
        if (row["epoch"], row["index"]) != (epoch, index) or (
            row["patient_id"],
            row["view"],
        ) != sequences[index][0]:
            raise ValueError("Checkpoint sequence mismatch")
