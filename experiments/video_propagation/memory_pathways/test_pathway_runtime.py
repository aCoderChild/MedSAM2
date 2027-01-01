import io
import torch
import numpy as np
from PIL import Image
from pathway_dependencies import adapter, base, C
from instrument_memory_pathways import Trace, propagate


import pytest
from pathlib import Path


@pytest.mark.skipif(
    not base.BASE.exists()
    or not Path("checkpoints/M2_coarse_seed17/last.pt").exists()
    or not Path(
        "outputs/native_propagation/phase_iii2/configurations/verified.csv"
    ).exists(),
    reason="Requires local verified M2 and base checkpoint",
)
def test_runtime():
    torch.set_num_threads(3)
    rng = np.random.default_rng(0)
    images = []
    for _ in range(3):
        buf = io.BytesIO()
        Image.fromarray(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)).save(
            buf, format="PNG"
        )
        images.append(buf.getvalue())
    ed = np.zeros((64, 64), "uint8")
    for c in (1, 2, 3):
        ed[10 * c : 10 * c + 10, 15:45] = c
    model = base.predictor("cpu")
    a = adapter(C + "_seed17")
    idx = torch.arange(128)
    t = Trace(2, idx)
    results = propagate(model, images, ed, a, False, replay=True)
    assert len(results) == 9
    output = propagate(model, images, ed, a, trace=t)
    assert torch.equal(t.samples[1]["adapted"], t.samples[1]["read_in"])
    assert np.array_equal(output["free", 1], propagate(model, images, ed, a)["free", 1])
    for q in (False, True):
        propagate(model, images, ed, a, q, True)
    print(
        t.errors,
        t.times,
        t.pointers,
        {k: list(v.shape) for k, v in t.samples[1].items()},
    )


if __name__ == "__main__":
    test_runtime()


@pytest.mark.skipif(not base.BASE.exists(), reason="Requires local base checkpoint")
def test_attention_and_reads(tmp_path):
    torch.set_num_threads(3)
    from evaluate_memory_interventions import attention, summarize
    from probe_anatomical_content import probes
    from pathway_dependencies import A, W, build_adapter

    rng = np.random.default_rng(1)
    images = []
    for _ in range(3):
        buf = io.BytesIO()
        Image.fromarray(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)).save(
            buf, format="PNG"
        )
        images.append(buf.getvalue())
    ed = np.zeros((64, 64), "uint8")
    for c in (1, 2, 3):
        ed[10 * c : 10 * c + 10, 15:45] = c
    model = base.predictor("cpu")
    for name in (A, W):
        a = build_adapter(name).eval()
        with torch.no_grad():
            if name == W:
                a.center.zero_()
                a.transform.copy_(torch.eye(256))
            a.proj[-1].weight.normal_(std=0.001)
        t = Trace(2, torch.randperm(1024)[:128])
        propagate(model, images, ed, a, trace=t)
        pair, read, tags = summarize(t, ed, ed)
        rows = list(attention(t, tags))
        assert rows and all(
            abs(
                sum(r[f"ed{k}"] for k in range(4)) + r["unclassified"] - r["frame_mass"]
            )
            < 1e-5
            for r in rows
            if r["memory_frame"] == 0
        )
        assert torch.equal(t.samples[1]["read_in"], t.samples[1]["adapted"])
        banks = {(s, s, "2CH"): pair for s in ("train", "validation")}
        assert not probes(banks, tmp_path).empty
        assert (
            probes(
                {k: [(pair[1][0], read)] for k in banks},
                tmp_path / "es",
                reads_only=True,
            )
            .transfer.isna()
            .all()
        )


def test_failed_hook_install_restores_model():
    import pytest
    from instrument_memory_pathways import instrument
    from types import SimpleNamespace

    previous = object()
    m = SimpleNamespace(
        query_adapter=previous,
        image_encoder=torch.nn.Identity(),
        _apply_query_adapter=object(),
        _encode_new_memory=object(),
    )
    m.set_query_adapter = lambda a: setattr(m, "query_adapter", a)
    before = vars(m).copy()
    with pytest.raises(AttributeError, match="memory_encoder"):
        with instrument(m, None, False, False, Trace(2, torch.arange(32))):
            pytest.fail("Incomplete trace must fail")
    assert vars(m) == before
    assert not m.image_encoder._forward_hooks
