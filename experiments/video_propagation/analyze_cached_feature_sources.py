"""Frozen endpoint diagnostics from the II.23 pooled cache. No backbone execution."""

import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from analyze_adapter_grid import ROOT
from probe_feature_geometry import axes, BASE, SHA

CACHE = Path("outputs/temporal_correspondence/ii23/cache")
OUT = ROOT / "cached_probe"


def archived_endpoint_cache(folder):
    """Only the frozen II.23 snapshot lacks the current completion manifest."""
    from experiments.common.feature_cache import digest

    expected = {
        "fpn0.npy": "ad960b9412e9b86041ee71b8a49c4c2b67a749148f76d1e47fc8544665251e4e",
        "fpn1.npy": "e8f381855c16bcaf61110439c3d605cb92235f255cf9e3338ede7195acd34176",
        "fpn2.npy": "a726ef2f8cd5b3de88dc841ba129de7030118d01cbbe5b9f93ca494f56556084",
        "labels512.npy": "c9b30f19f6dc07059cdc326d7db66acef4a9e09287fabb4f6becad01f1bcd063",
        "metadata.json": "364fa6e9a538cd06982a0b2017e869018f7bf757d4a51137a734a0320afeb78d",
    }
    if any(digest(folder / name) != sha for name, sha in expected.items()):
        raise ValueError("Unrecognized historical endpoint cache")
    return json.loads((folder / "metadata.json").read_text())


def bank(meta, split, seed):
    membership = pd.read_csv(ROOT / "configurations" / f"{split}_membership.csv")
    keys = [
        (p, v, phase)
        for p, v in membership.itertuples(index=False, name=None)
        for phase in ("ED", "ES")
    ]
    lookup = {
        (p, v, phase): i
        for i, (s, p, v, phase, _) in enumerate(meta["rows"])
        if s == split
    }
    assert len(lookup) == sum(r[0] == split for r in meta["rows"])
    rows = [lookup[k] for k in keys]
    rng = np.random.default_rng(seed)
    loc = np.stack([rng.choice(1024, 64, replace=False) for _ in rows])
    labels = np.load(CACHE / "labels512.npy", mmap_mode="r")
    y = torch.tensor(labels[rows, 8::16, 8::16], dtype=torch.float32)[:, None]
    hard = (y == 0) & (F.max_pool2d(y, 3, 1, 1) > 0)
    edge = (y > 0) & (-F.max_pool2d(-y, 3, 1, 1) == 0)
    idx = (np.arange(len(rows))[:, None], loc)
    result = {
        k: t.flatten(1)[idx].flatten()
        for k, t in [("y", y.long()), ("hard", hard), ("edge", edge)]
    }
    for key, f in [("R1", "fpn1"), ("R4", "fpn2")]:
        x = np.load(CACHE / (f + ".npy"), mmap_mode="r")
        assert x.shape == (1800, 256, 32, 32) and x.dtype == np.float16
        result[key] = torch.from_numpy(
            np.concatenate([x[i].reshape(256, 1024).T[j] for i, j in zip(rows, loc)])
        ).float()
    return result


def knn(x, z, labels):
    reference = F.normalize(x).T.contiguous()
    return torch.cat(
        [
            labels[(batch @ reference).topk(5).indices].mode(1).values
            for batch in F.normalize(z).split(256)
        ]
    )


def main():
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    meta = archived_endpoint_cache(CACHE)
    assert (
        meta["manual_only"]
        and meta["checkpoint_sha256"]
        == SHA
        == hashlib.sha256(BASE.read_bytes()).hexdigest()
    )
    assert len(meta["rows"]) == 1800 and {r[0] for r in meta["rows"]} == {
        "train",
        "validation",
    }
    tr = bank(meta, "train", 17)
    va = bank(meta, "validation", 29)
    ck = torch.load(BASE, map_location="cpu", weights_only=True)
    ck = ck.get("model", ck)
    w = ck["sam_mask_decoder.conv_s1.weight"]
    bias = ck["sam_mask_decoder.conv_s1.bias"]
    assert w.shape == (64, 256, 1, 1)
    for b in [tr, va]:
        b["R2"] = F.linear(b["R1"], w[:, :, 0, 0], bias)
        b["R3"] = b["R2"].repeat(1, 4)
        torch.testing.assert_close(
            F.normalize(b["R3"]), F.normalize(b["R2"]).repeat(1, 4) / 2
        )
    for k in ("R1", "R4"):
        m, _, u = axes(tr[k])
        for b in [tr, va]:
            b[k + "_pca64"] = ((b[k].double() - m) @ u[:64].T).float()
    rows = []
    spectra = {}
    conf = []
    preds = {}
    for key in ("R1", "R2", "R3", "R4", "R1_pca64", "R4_pca64"):
        for ds, b in [("train", tr), ("validation", va)]:
            data = b[key]
            _, e, _ = axes(data)
            prob = e / e.sum()
            corr = torch.corrcoef(data.T).nan_to_num()
            spectra[key + "_" + ds] = e.tolist()
            rows.append(
                dict(
                    source=key,
                    split=ds,
                    dim=data.shape[1],
                    tokens=len(data),
                    norm=data.norm(dim=1).mean().item(),
                    variance=data.var(0).mean().item(),
                    abs_corr=corr.abs()[~torch.eye(len(corr), dtype=torch.bool)]
                    .mean()
                    .item(),
                    effective_rank=float(
                        torch.exp(-torch.special.xlogy(prob, prob).sum())
                    ),
                    pc95=int(torch.searchsorted(prob.cumsum(0), 0.95)) + 1,
                    leading_share=prob[0].item(),
                )
            )
        for norm in ("raw", "zscore"):
            x, z = tr[key], va[key]
            if norm == "zscore":
                mu = x.mean(0)
                sigma = x.std(0).clamp_min(1e-6)
                x, z = (x - mu) / sigma, (z - mu) / sigma
            # Equal block replication preserves cosine exactly. Reuse the ordering to fix ties.
            pred = preds["R2", norm] if key == "R3" else knn(x, z, tr["y"])
            preds[key, norm] = pred
            y = va["y"]
            hard = va["hard"]
            edge = va["edge"]
            metrics = {
                "accuracy": pred == y,
                "hard_bg_fpr": pred[hard] > 0,
                "edge_fn": pred[edge] == 0,
                "far_bg_fpr": pred[(y == 0) & ~hard] > 0,
            }
            for c in range(4):
                metrics[f"recall_{c}"] = pred[y == c] == c
            rows[-1].update(
                {norm + "_" + k: v.float().mean().item() for k, v in metrics.items()}
            )
            for region, mask in [("all", y >= 0), ("outer", hard), ("inner", edge)]:
                counts = torch.bincount(y[mask] * 4 + pred[mask], minlength=16)
                for i, n in enumerate(counts.tolist()):
                    conf.append(
                        dict(
                            source=key,
                            norm=norm,
                            region=region,
                            truth=i // 4,
                            prediction=i % 4,
                            count=n,
                        )
                    )
    pd.DataFrame(rows).to_csv(OUT / "representation_statistics.csv", index=False)
    pd.DataFrame(conf).to_csv(OUT / "confusion.csv", index=False)
    (OUT / "spectra.json").write_text(json.dumps(spectra))
    print("queries,outer,inner", len(y), int(hard.sum()), int(edge.sum()))


if __name__ == "__main__":
    main()
