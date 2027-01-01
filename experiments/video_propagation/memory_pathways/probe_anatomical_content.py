"""Paired ED/ES token banks, shared by cached and native analyses."""

import json
import torch
import numpy as np
import pandas as pd
import torch.nn.functional as F
from pathway_dependencies import OUT, ROOT, CACHE, base, adapter


def grid(mask):
    y = torch.as_tensor(np.array(mask), dtype=torch.long)
    y = F.interpolate(y[None, None].float(), 512, mode="nearest-exact")[0, 0].long()
    fractions = F.avg_pool2d(F.one_hot(y, 4).permute(2, 0, 1).float(), 16)
    purity, cls = fractions.max(0)
    edge = (
        F.max_pool2d(cls.float()[None], 3, 1, 1)[0]
        != -F.max_pool2d(-cls.float()[None], 3, 1, 1)[0]
    )
    return cls.flatten(), purity.flatten() >= 0.75, edge.flatten()


def probes(data, out, device="cpu", reads_only=False):
    # Each item contains two endpoint samples with shared indices in order ED, ES.
    rows = []
    spectra = {}
    meta = []
    for (split, pid, view), pair in data.items():
        for phase, (tags, feat) in enumerate(pair):
            y, ok, edge = tags
            meta.append(
                pd.DataFrame(
                    dict(
                        patient_id=pid,
                        view=view,
                        split=split,
                        phase=1 if reads_only else phase,
                        y=y.numpy(),
                        ok=ok.numpy(),
                        edge=edge.numpy(),
                    )
                )
            )
    d = pd.concat(meta, ignore_index=True)
    valid = torch.tensor(d.ok.to_numpy())
    train = valid & torch.tensor((d.split == "train").to_numpy())
    val = valid & torch.tensor((d.split == "validation").to_numpy())
    y = torch.tensor(d.y.to_numpy())
    for key in feat:
        x = torch.stack([f[key] for pair in data.values() for _, f in pair]).float()
        assert torch.isfinite(x).all()
        n = x.shape[1]
        x = x.flatten(0, 1)
        xtr = x[train].double()
        xv = x[val].double()
        if xtr.abs().sum() == 0:
            continue
        mu = xtr.mean(0)
        sd = xtr.std(0).clamp_min(1e-6)
        u = (xtr - mu) / sd
        v = (xv - mu) / sd
        Y = F.one_hot(y[train], 4).double()
        # Four identical blocks divide the minimum L2 penalty by four.
        ridge = 0.04 if key == "repeated" else 0.01
        W = torch.linalg.solve(
            u.T @ u + len(u) * ridge * torch.eye(u.shape[1]), u.T @ (Y - Y.mean(0))
        )
        lin = (v @ W + Y.mean(0)).argmax(1)
        z = F.normalize(x)
        ref = z[train].T.contiguous().to(device)
        near = torch.cat(
            [
                y[train][(q.to(device) @ ref).topk(5).indices.cpu()].mode(1).values
                for q in z[val].split(256)
            ]
        )
        means = torch.stack([z[train & (y == i)].mean(0) for i in range(4)])
        sim = z[val] @ means.T
        same = sim.gather(1, y[val, None]).flatten()
        tests = d.loc[val.numpy()].copy()
        tests["norm"] = x[val].norm(dim=1).numpy()
        tests["within"] = same.numpy()
        tests["between"] = ((sim.sum(1) - same) / 3).numpy()
        tests["linear"] = (lin == y[val]).numpy()
        tests["knn"] = (near == y[val]).numpy()
        tests["pred_fg"] = (near != 0).numpy()
        for ds, values in [("train", xtr), ("validation", xv)]:
            lam = base.axes(values)[1]
            prob = lam / lam.sum()
            spectra[key + "_" + ds] = dict(
                rank=float((-torch.special.xlogy(prob, prob).sum()).exp()),
                eigenvalues=lam.tolist(),
            )
        transfer = torch.full_like(y, -1)
        for i in range(0, 0 if reads_only else len(y), 2 * n):
            ed = torch.arange(i, i + n)[valid[i : i + n]]
            es = torch.arange(i + n, i + 2 * n)
            if len(ed):
                transfer[es] = y[ed[(z[es] @ z[ed].T).argmax(1)]]
        tests["transfer"] = np.where(
            tests.phase == 1, (transfer[val] == y[val]).float().numpy(), np.nan
        )
        if reads_only:
            tests["transfer"] = np.nan
        tests["stage"] = key
        rows.append(
            tests.groupby(["stage", "patient_id", "view", "phase", "y", "edge"])
            .agg(
                count=("y", "size"),
                **{
                    c: (c, "mean")
                    for c in [
                        "norm",
                        "within",
                        "between",
                        "linear",
                        "knn",
                        "transfer",
                        "pred_fg",
                    ]
                },
            )
            .reset_index()
        )
    out.mkdir(exist_ok=True, parents=True)
    results = pd.concat(rows, ignore_index=True)
    results.to_csv(out / "token_metrics.csv", index=False)
    (out / "spectra.json").write_text(json.dumps(spectra))
    return results


@torch.no_grad()
def cached():
    torch.set_num_threads(4)
    from analyze_cached_feature_sources import archived_endpoint_cache

    meta = archived_endpoint_cache(CACHE)
    assert meta["checkpoint_sha256"] == base.SHA
    lookup = {tuple(r[:4]): i for i, r in enumerate(meta["rows"])}
    arrays = [
        np.load(CACHE / (k + ".npy"), mmap_mode="r")
        for k in ("fpn0", "fpn1", "fpn2", "labels512")
    ]
    ck = torch.load(base.BASE, weights_only=True, map_location="cpu")
    ck = ck.get("model", ck)
    w, b = [ck["sam_mask_decoder.conv_s1." + k] for k in ["weight", "bias"]]
    models = {
        r: adapter(r) for r in pd.read_csv(ROOT / "configurations/verified.csv").run
    }
    data = {}
    idx = torch.randperm(1024, generator=torch.Generator().manual_seed(33))[:128]
    for split, limit in [("train", 40), ("validation", 100)]:
        for pid, view in (
            pd.read_csv(ROOT / "configurations" / (split + "_membership.csv"))
            .iloc[:limit]
            .itertuples(index=False, name=None)
        ):
            pair = []
            for phase in ("ED", "ES"):
                i = lookup[split, pid, view, phase]
                f0, f1, f2 = [
                    torch.from_numpy(a[i].copy()).float()[None] for a in arrays[:3]
                ]
                projected = F.conv2d(f1, w, b)
                feats = dict(
                    FPN0=f0,
                    FPN1=f1,
                    FPN2=f2,
                    projected=projected,
                    repeated=projected.repeat(1, 4, 1, 1),
                )
                for name, a in models.items():
                    r = a(projected, f2)
                    feats[name] = r
                    feats[name + "_residual"] = r - f2
                pair.append(
                    (
                        tuple(v[idx] for v in grid(arrays[3][i])),
                        {k: v.flatten(2)[0].T[idx] for k, v in feats.items()},
                    )
                )
            data[split, pid, view] = pair
    # One common training-fitted conditioning control, fixed across validation.
    x = torch.cat(
        [
            f["FPN2"]
            for (split, _, _), pair in data.items()
            if split == "train"
            for _, f in pair
        ]
    )
    mu, T = base.whiten(*base.axes(x))
    for pair in data.values():
        for _, f in pair:
            f["white_control"] = (f["FPN2"] - mu) @ T.T
    probes(data, OUT / "cached")


if __name__ == "__main__":
    cached()
