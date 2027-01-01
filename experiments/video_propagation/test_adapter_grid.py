import torch
from probe_feature_geometry import axes, whiten
from feature_adapters import build_adapter


def test_whitening():
    torch.manual_seed(29)
    x = torch.randn(2048, 256) * torch.linspace(0.1, 3, 256)
    m, w = whiten(*axes(x))
    z = (x - m) @ w.T
    assert torch.allclose(torch.cov(z.T), torch.eye(256), atol=2e-5)
    assert torch.isfinite(whiten(*axes(torch.zeros_like(x)))[1]).all()


def test_sources():
    x = torch.randn(1, 256, 32, 32)
    raw = torch.randn(1, 256, 64, 64)
    for name in ("M3a_pre", "M4_white"):
        a = build_adapter(name)
        if name == "M4_white":
            a.center.zero_()
            a.transform.copy_(torch.diag(torch.linspace(0.5, 2, 256)))
        assert torch.equal(a(raw, x), x)
        a(raw, x).square().mean().backward()
        assert a.proj[-1].weight.grad.abs().sum() > 0
        assert sum(p.numel() for p in a.parameters()) == 33601


def test_es_target_after_propagation(monkeypatch):
    import train_feature_adapters as t

    events = []

    class Tracker:
        def track_step(self, **kw):
            i = kw["frame_idx"]
            events.append(("track", i))
            assert (kw["mask_inputs"] is not None) == (i == 0)
            for bank in kw["output_dict"].values():
                for out in bank.values():
                    assert not out["pred_masks_high_res"].requires_grad
            return {"pred_masks_high_res": torch.ones((1, 1, 2, 2), requires_grad=True)}

    def mask(row, cls, device):
        events.append(("mask", row["frame_index"]))
        return torch.ones((1, 1, 2, 2))

    monkeypatch.setattr(t, "mask_tensor", mask)
    monkeypatch.setattr(t, "image_tensor", lambda row, device: None)
    monkeypatch.setattr(t, "frame_features", lambda model, x: (None, None, None))
    seq = [dict(frame_index=i) for i in range(3)]
    loss = t.sequence_loss(Tracker(), seq, seq[0], seq[-1], 1, "cpu", False)
    loss.backward()
    assert events == [
        ("mask", 0),
        ("track", 0),
        ("track", 1),
        ("track", 2),
        ("mask", 2),
    ]


def test_train_only_fit():
    import probe_feature_geometry as p
    import pytest

    with pytest.raises(ValueError):
        p.fit_geometry(torch.randn(64, 256), [], "validation")


def test_unique_frames_and_direction():
    from evaluate_unique_frame_grid import ordered

    rows = [
        dict(
            frame_index=i,
            source="half_sequence",
            patient_id="a",
            view="2CH",
            image={"bytes": bytes([i])},
        )
        for i in range(4)
    ]
    import pytest
    from select_propagation_frames import select

    ed = dict(rows[0], source="endpoint", phase="ED", gt_manual=True)
    es = dict(rows[-1], source="endpoint", phase="ES", gt_manual=True)
    seq = rows[::-1] + [ed, es]
    assert ordered(seq, ed, es) == [bytes([i]) for i in range(4)]
    assert ordered(seq, dict(ed, frame_index=3), dict(es, frame_index=0)) == [
        bytes([i]) for i in reversed(range(4))
    ]
    assert select(seq, ed, es, "endpoint")[1]["frame_ids"] == "0,3"
    for bad in (seq + [rows[0]], rows[1:], seq + [dict(ed, view="4CH")]):
        with pytest.raises(ValueError):
            ordered(bad, ed, es)


def test_foreground_and_pairing():
    import analyze_adapter_grid as s
    import pandas as pd
    import pytest

    df = pd.DataFrame(
        [
            dict(
                protocol=p,
                view=v,
                adapter_mode=s.N,
                patient_id=i,
                lv_cavity_dice=0.9,
                myocardium_dice=0.6,
                left_atrium_dice=0.75,
                background_dice=1.0,
                lv_epi_dice=1.0,
                hard_background_fpr=0.2,
            )
            for p in s.BLOCKS
            for v in ["2CH", "4CH"]
            for i in range(50)
        ]
    )
    assert (s.prepare(df)[0][s.DICE] == 0.75).all()
    with pytest.raises(ValueError):
        s.prepare(df.iloc[1:])
    st = s.estimate(pd.Series([-0.2, 0.2, 0, float("nan")]), "hard_background_fpr")
    assert (st["win"], st["tie"], st["loss"], st["n_patients"]) == (1, 1, 1, 3)


def test_cached_raw_feature_expands_per_object():
    from sam2.sam2_video_predictor import SAM2VideoPredictor

    model = object.__new__(SAM2VideoPredictor)
    torch.nn.Module.__init__(model)
    model.num_feature_levels = 3
    raw = torch.randn(1, 256, 64, 64)
    maps = [torch.randn(1, c, n, n) for c, n in ((32, 128), (64, 64), (256, 32))]
    cached = {"backbone_fpn": maps, "vision_pos_enc": maps, "raw_fpn1": raw}
    state = {"cached_features": {0: (torch.empty(1, 3, 512, 512), cached)}}
    _, _, feats, _, sizes = model._get_image_feature(state, 0, 3)
    assert feats.raw_fpn1.data_ptr() == raw.data_ptr()
    assert feats.raw_fpn1.shape == (3, 256, 64, 64)
    model.set_query_adapter(build_adapter("M3a_pre"))
    assert torch.equal(model._apply_query_adapter(feats, sizes)[-1], feats[-1])


def test_score_precision_and_recall():
    import evaluate_unique_frame_grid as e
    import io
    import numpy as np
    from PIL import Image

    y = np.zeros((20, 20), dtype=np.uint8)
    y[1:5, 1:5] = 1
    y[6:10, 6:10] = 2
    y[11:15, 11:15] = 3
    buf = io.BytesIO()
    Image.fromarray(y).save(buf, format="PNG")
    p = y.copy()
    p[1:3, 1:5] = 0
    s = e.score(p, dict(mask={"bytes": buf.getvalue()}, spacing_y=1.0, spacing_x=1.0))
    assert s["lv_cavity_recall"] == 0.5 and s["lv_cavity_precision"] == 1.0
    assert s["lv_epi_recall"] == 0.75


def test_grid_rejects_mixed_rows():
    import analyze_adapter_grid as s
    import pandas as pd
    import pytest

    manifest = pd.DataFrame(
        [
            dict(
                patient_id=p,
                view=v,
                protocol=q,
                frame_policy="unique_ed_es_v1",
                frame_ids="0,1",
                frame_sha256=str(p),
                n_frames=2,
            )
            for p in range(50)
            for v in ["2CH", "4CH"]
            for q in s.BLOCKS
        ]
    )
    runs = [s.N, "M1_identity"] + [
        f"{k}_seed{i}" for k in (s.C, s.P, s.A, s.W) for i in [17, 29, 41]
    ]
    data = pd.concat([manifest.assign(adapter_mode=r) for r in runs], ignore_index=True)
    for suffix in ["dice", "nsd", "boundary_f1", "hd95", "precision", "recall"]:
        for cls in s.FG + ["lv_epi"]:
            data[cls + "_" + suffix] = 0.7
    s.validate_grid(data, manifest)
    for col in ["frame_ids", "frame_sha256", "frame_policy"]:
        d = data.copy()
        d.loc[0, col] = "historical"
        with pytest.raises(ValueError):
            s.validate_grid(d, manifest)


def test_independent_resume_and_frozen_weights(tmp_path, monkeypatch):
    import sys
    import pytest
    import train_feature_adapters as t
    from torch import nn

    class Toy(nn.Module):
        def __init__(self):
            super().__init__()
            self.base = nn.Linear(1, 1)

        def set_query_adapter(self, a):
            self.query_adapter = a

    monkeypatch.setattr(t, "build_sam2_video_predictor", lambda *args, **kwargs: Toy())
    row = {"image": {"bytes": b"cine"}, "frame_index": 0}
    monkeypatch.setattr(
        t,
        "load_sequences",
        lambda root: [((str(i), "2CH"), [row], row, row) for i in range(2)],
    )
    steps = []

    def loss(model, *args, **kwargs):
        assert all(not p.requires_grad for p in model.base.parameters())
        steps.append(1)
        return model.query_adapter.gamma.square()

    monkeypatch.setattr(t, "sequence_loss", loss)
    ck = tmp_path / "base"
    ck.write_bytes(b"fixture")
    args = [
        "train",
        "--mode",
        "M2_coarse",
        "--checkpoint",
        str(ck),
        "--device",
        "cpu",
        "--output-root",
        str(tmp_path),
        "--verify-update",
    ]
    monkeypatch.setattr(sys, "argv", args + ["--stop-after", "1"])
    t.main()
    assert len(steps) == 3 and not (tmp_path / "complete.json").exists()
    monkeypatch.setattr(sys, "argv", args)
    t.main()
    t.main()
    assert len(steps) == 6 and (tmp_path / "complete.json").exists()
    row["image"]["bytes"] = b"changed"
    with pytest.raises(ValueError):
        t.main()
