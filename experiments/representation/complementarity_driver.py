"""Run-state utilities for resumable Phase I.5 probe jobs."""

from __future__ import annotations
import random
import numpy as np
import torch

try:
    from .complementarity_matrix import (
        ALL_SPECS,
        SEEDS,
        train_run_count as train_run_count,
    )
except ImportError:
    from complementarity_matrix import (
        ALL_SPECS,
        SEEDS,
        train_run_count as train_run_count,
    )


def run_plan():
    return [
        (s.name, seed)
        for s in ALL_SPECS
        for seed in SEEDS
        if s.name != "B1_fpn2_control"
    ]


def capture_rng():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
