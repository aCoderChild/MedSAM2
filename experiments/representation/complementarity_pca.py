"""Leakage-safe normalization and fixed PCA transforms for Phase I.5."""

from __future__ import annotations
from pathlib import Path
import numpy as np


def fit_normalization(features, train_indices):
    x = (
        np.asarray(features[train_indices], dtype=np.float32)
        .transpose(0, 2, 3, 1)
        .reshape(-1, features.shape[1])
    )
    mean = x.mean(0)
    std = np.maximum(x.std(0), 1e-6)
    return mean.astype("float32"), std.astype("float32")


def fit_pca(features, train_indices, out_dim=256, seed=20261230, max_tokens=50000):
    mean, std = fit_normalization(features, train_indices)
    x = (
        np.asarray(features[train_indices], dtype=np.float32)
        .transpose(0, 2, 3, 1)
        .reshape(-1, features.shape[1])
    )
    rng = np.random.default_rng(seed)
    n = min(max_tokens, len(x))
    ids = rng.choice(len(x), n, replace=False)
    z = (x[ids] - mean) / std
    _, s, vh = np.linalg.svd(z, full_matrices=False)
    components = vh[:out_dim].astype("float32")
    variance = (s * s / max(1, n - 1)).astype("float32")
    return {
        "mean": mean,
        "std": std,
        "components": components,
        "explained_variance": variance,
        "seed": seed,
        "sampled_tokens": n,
        "input_channels": features.shape[1],
        "output_channels": out_dim,
    }


def transform(features, params):
    x = np.asarray(features, dtype=np.float32)
    z = (x - params["mean"][None, :, None, None]) / params["std"][None, :, None, None]
    z = np.einsum("nchw,oc->nohw", z, params["components"], optimize=True)
    assert np.isfinite(z).all()
    return z.astype("float32")


def save_pca(path: Path, params):
    np.savez(path, **params)
