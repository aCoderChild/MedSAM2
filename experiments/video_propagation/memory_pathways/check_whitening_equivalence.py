"""Fold fixed whitening into a pointwise affine control, then test the actual ordering."""

import torch
import json
import numpy as np
from pathway_dependencies import OUT, CACHE, adapter, C, base
from analyze_cached_feature_sources import bank
import torch.nn.functional as F


def fold(layer, mu, T):
    w = layer.weight.flatten(1) @ T
    return w[:, :, None, None], layer.bias - w @ mu


@torch.no_grad()
def run():
    torch.set_num_threads(4)
    torch.manual_seed(17)
    from analyze_cached_feature_sources import archived_endpoint_cache

    meta = archived_endpoint_cache(CACHE)
    assert meta["checkpoint_sha256"] == base.SHA
    x = bank(meta, "train", 17)["R4"]
    mu, T = base.whiten(*base.axes(x))
    a = adapter(C + "_seed17").double()
    mu, T = mu.double(), T.double()
    w, b = fold(a.proj[0], mu, T)
    results = {}

    def transform(z):
        return F.conv2d(z - mu[None, :, None, None], T[:, :, None, None])

    def head(z, r):
        return z + a.gamma * a.proj[2](F.gelu(r))

    for k, z in [
        ("synthetic", torch.randn(4, 256, 32, 32, dtype=torch.double)),
        (
            "training",
            torch.from_numpy(
                np.load(CACHE / "fpn2.npy", mmap_mode="r")[:4].copy()
            ).double(),
        ),
    ]:
        assert all(r[0] == "train" for r in meta["rows"][:4])
        left = head(z, a.proj[0](transform(z)))
        right = head(z, F.conv2d(z, w, b))
        true = head(z, a.proj[0](a.norm(transform(z))))
        naive = head(z, F.conv2d(a.norm(z), w, b))
        # M2 residual is invariant to a uniform offset for ANY trainable parameters.
        change = (
            (a.proj(a.norm(transform(z + 0.1))) - a.proj(a.norm(transform(z))))
            .abs()
            .max()
        )
        results[k] = dict(
            control_max=float((left - right).abs().max()),
            naive_max=float((true - naive).abs().max()),
            raw_shift=float(
                ((a(None, z + 0.1) - z - 0.1) - (a(None, z) - z)).abs().max()
            ),
            white_shift=float(change),
        )
        assert (
            results[k]["control_max"] < 1e-9
            and results[k]["raw_shift"] < 1e-9
            and change > 1e-5
        )
    (OUT / "folding.json").write_text(json.dumps(results, indent=2))
    print(results)


if __name__ == "__main__":
    run()
