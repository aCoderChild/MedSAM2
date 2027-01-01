"""Run-state utilities for resumable Phase I.5 probe jobs."""
from __future__ import annotations
import json, random
from pathlib import Path
import numpy as np
import torch
try:
    from .complementarity_matrix import ALL_SPECS, SEEDS, train_run_count
except ImportError:
    from complementarity_matrix import ALL_SPECS, SEEDS, train_run_count

def run_key(config, seed): return f'{config}_seed{seed}'
def state_path(root, config, seed): return Path(root)/config/'checkpoints'/f'{run_key(config,seed)}_last.pt'
def best_path(root, config, seed): return Path(root)/config/'checkpoints'/f'{run_key(config,seed)}.pt'
def completed(root, config, seed): return best_path(root,config,seed).exists() and state_path(root,config,seed).exists()
def run_plan(): return [(s.name,seed) for s in ALL_SPECS for seed in SEEDS if s.name!='B1_fpn2_control']
def capture_rng(): return {'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state()}
def restore_rng(state):
    random.setstate(state['python']); np.random.set_state(state['numpy']); torch.set_rng_state(state['torch'])
