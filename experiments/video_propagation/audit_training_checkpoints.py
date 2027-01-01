"""Reconcile the historical runs with train/validation data and the pinned revision."""

from pathlib import Path
import hashlib
import json
import io
import pandas as pd
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
import torch
from probe_feature_geometry import BASE, SHA
from analyze_adapter_grid import ROOT
from feature_adapters import build_adapter

REV = "6120b33470ab6af797c82922ab1f7e2262a36815"


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def audit():
    from huggingface_hub import get_hf_file_metadata, hf_hub_url

    assert digest(BASE) == SHA
    data = Path("data/CAMUS")
    meta = []
    for sub in ("half_sequence/train", "half_sequence/validation", "ed_es/validation"):
        for p in sorted(data.glob(sub + "-*.parquet")):
            row = dict(file=str(p.relative_to(data)), sha256=digest(p))
            try:
                remote = get_hf_file_metadata(
                    hf_hub_url(
                        "MedOtter/CAMUS", row["file"], repo_type="dataset", revision=REV
                    ),
                    timeout=10,
                )
                row.update(
                    revision=remote.commit_hash,
                    etag=remote.etag,
                    match=remote.etag == row["sha256"] and REV == remote.commit_hash,
                )
            except Exception as exc:
                row.update(error=type(exc).__name__)
            meta.append(row)
    pd.DataFrame(meta).to_csv(ROOT / "configurations" / "data_hashes.csv", index=False)
    train = pd.concat(
        [
            pq.read_table(
                f, columns=["patient_id", "view", "phase", "gt_manual", "frame_index"]
            ).to_pandas()
            for f in sorted(data.glob("half_sequence/train-*.parquet"))
        ]
    )
    train = train[train.gt_manual & train.phase.isin(["ED", "ES"])]
    pairs = (
        train.pivot(index=["patient_id", "view"], columns="phase", values="frame_index")
        .dropna()
        .sort_index()
    )
    assert (
        len(pairs) == 800
        and train.patient_id.nunique() == 400
        and (pairs.ED != pairs.ES).all()
    )
    keys = list(pairs.index[:400])

    def read(sub):
        return [
            r
            for f in data.glob(sub + "/validation-*.parquet")
            for r in pq.read_table(f).to_pylist()
        ]

    def key(r):
        return (r["patient_id"], r["view"], r["frame_index"])

    seq = read("half_sequence")
    lookup = {key(r): r for r in seq if r["source"] == "half_sequence"}
    manual = {key(r): r for r in seq if r["source"] == "endpoint"}
    assert len(lookup) + len(manual) == len(seq) and len(manual) == 200
    ends = read("ed_es")
    assert len(ends) == 200
    for r in ends:
        assert r["gt_manual"] and r["source"] == "endpoint"
        other = manual[key(r)]
        assert np.array_equal(
            *[
                np.asarray(Image.open(io.BytesIO(i["image"]["bytes"])))
                for i in (r, lookup[key(r)])
            ]
        )
        for name in ["image", "mask"]:
            assert np.array_equal(
                *[
                    np.asarray(Image.open(io.BytesIO(i[name]["bytes"])))
                    for i in (r, other)
                ]
            )
        assert all((*key(r)[:2], j) in lookup for j in range(r["frame_index"] + 1))
    val = set(key(r)[:2] for r in ends)
    assert len(val) == 100 and not {x[0] for x in val} & set(train.patient_id)
    d = pd.read_csv(ROOT / "frame_metrics.csv")
    for _, g in d.groupby(["protocol", "adapter_mode"]):
        assert set(zip(g.patient_id, g["view"])) == val
    for group, rows in [("train", keys), ("validation", sorted(val))]:
        pd.DataFrame(rows, columns=["patient_id", "view"]).to_csv(
            ROOT / "configurations" / f"{group}_membership.csv", index=False
        )
    runs = []
    for r in pd.read_csv(ROOT.parent / "phase_iii1/checkpoint_audit.csv").itertuples():
        p = Path("checkpoints") / r.run / "last.pt"
        s = torch.load(p, map_location="cpu", weights_only=True)
        assert (
            digest(p) == r.sha256
            and s["checkpoint_sha256"] == SHA
            and r.run == f"{s['mode']}_seed{s['seed']}"
        )
        h = s["history"]
        assert h == json.loads(p.with_name("training_history.json").read_text())
        assert [(i["patient_id"], i["view"]) for i in h] == keys * 10
        assert all(
            divmod(j, 400) == (i["epoch"], i["index"])
            and np.isfinite(i["loss"])
            and 0 < i["adapter_grad_l1"] < np.inf
            for j, i in enumerate(h)
        )
        a = build_adapter(s["mode"])
        a.load_state_dict(s["adapter"], strict=True)
        assert all(torch.isfinite(x).all() for x in a.state_dict().values())
        optim = s["optimizer"]
        group = optim["param_groups"][0]
        assert all(float(x["step"]) == 4000 for x in optim["state"].values())
        assert group["lr"] == 1e-4 and group["weight_decay"] == 1e-4
        runs.append(
            dict(
                run=r.run,
                sha256=r.sha256,
                base=SHA,
                steps=len(h),
                params=sum(p.numel() for p in a.parameters()),
                lr=group["lr"],
                weight_decay=group["weight_decay"],
                gamma=float(a.gamma.detach()),
            )
        )
        pd.DataFrame(h).groupby("epoch").agg(
            {"loss": "mean", "adapter_grad_l1": "mean", "index": "size"}
        ).to_csv(ROOT / "training_logs" / (r.run + ".csv"))
    pd.DataFrame(runs).to_csv(ROOT / "configurations" / "verified.csv", index=False)
    print(
        "verified",
        len(runs),
        "runs",
        len(val),
        "views",
        sum(row.get("match", False) for row in meta),
        "of",
        len(meta),
        "remote hashes",
    )


if __name__ == "__main__":
    audit()
