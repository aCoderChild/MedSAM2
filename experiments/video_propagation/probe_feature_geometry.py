"""Phase III.2 source trace and training-only CAMUS reference bank."""

import hashlib, json, sys
from pathlib import Path
import torch
import torch.nn.functional as F
import numpy as np
import train_feature_adapters as t
from feature_adapters import build_adapter

BASE = Path("checkpoints/MedSAM2_latest.pt")
SHA = "c92743b99f00d078bf32a3afcc38aaa9faf1c1692dffe3eaa7a90938c1991060"
CONFIG = "configs/sam2.1_hiera_t512.yaml"
DATA = Path("data/CAMUS/half_sequence")


def predictor(device):
    assert hashlib.sha256(BASE.read_bytes()).hexdigest() == SHA
    return (
        t.build_sam2_video_predictor(
            CONFIG, str(BASE), device=device, mode="eval", apply_postprocessing=False
        )
        .eval()
        .requires_grad_(False)
    )


def axes(x):
    x = x.double()
    mu = x.mean(0)
    cov = torch.cov(x.T)
    val, vec = torch.linalg.eigh(cov)
    return mu, val.flip(0).clamp_min(0), vec.flip(1).T


def whiten(mu, e, v):
    return (
        mu.float(),
        (v / e.clamp_min(max(float(e[0]) * 1e-4, 1e-12)).sqrt()[:, None]).float(),
    )


@torch.no_grad()
def trace(model, device):
    torch.manual_seed(17)
    x = torch.randn(1, 3, 512, 512, device=device)
    refs = {}

    def capture(module, inputs, out):
        refs["pre"] = tuple(out["backbone_fpn"])

    def projection(module, inputs, out):
        assert inputs[0] is refs["pre"][1]
        refs["projected"] = out

    hooks = [
        model.image_encoder.register_forward_hook(capture),
        model.sam_mask_decoder.conv_s1.register_forward_hook(projection),
    ]
    model.set_query_adapter(None)
    original = model.forward_image(x)
    results = {}
    for mode in ["M1_identity", "M2_coarse", "M3_multiscale", "M3a_pre", "M4_white"]:
        a = build_adapter(mode).to(device)
        if mode == "M4_white":
            a.center.zero_()
            a.transform.copy_(torch.diag(torch.linspace(0.5, 2, 256, device=device)))
        model.set_query_adapter(a)
        b = model.forward_image(x)
        assert (
            b["backbone_fpn"][1] is refs["projected"]
            and b["backbone_fpn"][2] is refs["pre"][2]
        )
        if mode == "M3a_pre":
            assert b["raw_fpn1"] is refs["pre"][1]
        for name in ["backbone_fpn", "vision_pos_enc"]:
            assert all(torch.equal(u, w) for u, w in zip(original[name], b[name]))
        _, f, _, sizes = model._prepare_backbone_features(b)
        if mode != "M1_identity":

            def before(m, i):
                refs.update(source=i[0])

            a.norm.register_forward_pre_hook(before)
        y = model._apply_query_adapter(f, sizes)
        assert torch.equal(y[-1], f[-1])
        n = sum(p.numel() for p in a.parameters())
        results[mode] = dict(params=n)
        if n:
            assert n == 33601
            src = refs["source"]
            assert src.shape == (1, 256, 32, 32)
            if mode == "M3_multiscale":
                assert torch.allclose(
                    src,
                    F.avg_pool2d(refs["projected"], 2).repeat(1, 4, 1, 1),
                    atol=1e-5,
                )
            if mode == "M3a_pre":
                assert torch.allclose(src, F.avg_pool2d(refs["pre"][1], 2), atol=1e-5)
            if mode == "M2_coarse":
                assert torch.equal(src, refs["pre"][2])
            if mode == "M4_white":
                assert not torch.allclose(a.norm(src), a.norm(refs["pre"][2]))
            results[mode]["aligned"] = list(src.shape)
    for hook in hooks:
        hook.remove()
    model.set_query_adapter(None)
    results["raw"] = [list(x.shape) for x in refs["pre"]]
    results["projected"] = [list(x.shape) for x in b["backbone_fpn"]]
    return results


if __name__ == "__main__" and sys.argv[1] == "trace":
    torch.set_num_threads(3)
    print(json.dumps(trace(predictor("cpu"), "cpu"), indent=2))


@torch.no_grad()
def bank(model, seqs, seed):
    rng = np.random.default_rng(seed)
    from collections import defaultdict

    acc = defaultdict(list)
    for _, _, ed, es in seqs:
        for row in (ed, es):
            pre = model.image_encoder(t.image_tensor(row, "cuda"))["backbone_fpn"]
            raw = pre[1]
            dec = model.sam_mask_decoder.conv_s1(raw)
            labels = sum(c * t.mask_tensor(row, c, "cuda") for c in (1, 2, 3))
            y = F.interpolate(labels, (32, 32), mode="nearest-exact")
            hard = (y == 0) & (F.max_pool2d(y, 3, 1, 1) > 0)
            idx = rng.choice(1024, 64, replace=False)
            for k, x in zip(
                ("R1", "R2", "R4", "labels", "hard"),
                (F.avg_pool2d(raw, 2), F.avg_pool2d(dec, 2), pre[2], y, hard),
            ):
                acc[k].append(x.flatten(2)[0].T[idx].cpu())
    return {k: torch.cat(v) for k, v in acc.items()}


def classify(train, val, y, z, hard):
    import numpy as np

    train = F.normalize(train.float(), dim=1).cuda()
    val = F.normalize(val.float(), dim=1).cuda()
    votes = torch.cat(
        [
            y[(x @ train.T).topk(5).indices.cpu()].mode(dim=1).values
            for x in val.split(512)
        ]
    )
    result = {
        "accuracy": float((votes == z).float().mean()),
        "hard_bg_fpr": float((votes[hard] > 0).float().mean()),
    }
    for c in range(4):
        result[f"recall_{c}"] = float((votes[z == c] == c).float().mean())
    return result


def fit_geometry(x, keys, split):
    if (
        split != "train"
        or len(keys) != 400
        or len(set(keys)) != 400
        or len(set(i[0] for i in keys)) != 200
    ):
        raise ValueError("Expected training-only cohort")
    center, transform = whiten(*axes(x))
    assert torch.isfinite(transform).all()
    return dict(center=center, transform=transform, keys=keys, split=split, base=SHA)


def probe(out):
    import pandas as pd

    model = predictor("cuda")
    (out / "runtime_trace.json").write_text(json.dumps(trace(model, "cuda")))
    seqs = t.load_sequences(DATA, "train")[:400]
    keys = [x[0] for x in seqs]
    assert len(keys) == 400 and len({k[0] for k in keys}) == 200
    train = bank(model, seqs, 17)
    del seqs
    fit = fit_geometry(train["R4"], keys, "train")
    center, transform = fit["center"], fit["transform"]
    torch.save(fit, out / "fit.pt")
    seqs = t.load_sequences(DATA, "validation")
    assert len(seqs) == 100 and not set(k[0] for k in keys) & {x[0][0] for x in seqs}
    val = bank(model, seqs, 29)
    for b in (train, val):
        b["R3"] = b["R2"].repeat(1, 4)
        b["R4_white"] = (b["R4"] - center) @ transform.T
    for key in ("R1", "R4"):
        m, _, u = axes(train[key])
        for b in (train, val):
            b[key + "_pca64"] = ((b[key].double() - m) @ u[:64].T).float()
    results = []
    spectra = {}
    for k in train:
        if k in ("labels", "hard"):
            continue
        x = train[k]
        z = val[k]
        for split, data in [("train", x), ("validation", z)]:
            _, lam, _ = axes(data)
            prob = lam / lam.sum()
            corr = torch.corrcoef(data.T).nan_to_num()
            spectra[k + "_" + split] = lam.tolist()
            results.append(
                dict(
                    source=k,
                    split=split,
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
                )
            )
        # Tie handling and training data are identical for duplicated channels.
        for norm in ("raw", "zscore"):
            a, b = x, z
            if norm == "zscore":
                mean = x.mean(0)
                std = x.std(0).clamp_min(1e-6)
                a, b = (x - mean) / std, (z - mean) / std
            results[-1].update(
                {
                    norm + "_" + name: r
                    for name, r in classify(
                        a,
                        b,
                        train["labels"].flatten().long(),
                        val["labels"].flatten().long(),
                        val["hard"].flatten(),
                    ).items()
                }
            )
    pd.DataFrame(results).to_csv(out / "representation_statistics.csv", index=False)
    (out / "spectra.json").write_text(json.dumps(spectra))


if __name__ == "__main__" and sys.argv[1] == "probe":
    probe(Path(sys.argv[2]))
