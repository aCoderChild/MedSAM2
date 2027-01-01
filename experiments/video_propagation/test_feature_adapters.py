import torch
from feature_adapters import IdentityAdapter, ResidualAdapter
from sam2.modeling.sam2_base import SAM2Base


def test_identity_equivalence():
    e1 = torch.randn(2, 256, 64, 64)
    e2 = torch.randn(2, 256, 32, 32)
    m = IdentityAdapter()
    assert torch.equal(m(e1, e2), e2)


def test_residual_initial_equivalence_and_gradients():
    e1 = torch.randn(2, 256, 64, 64)
    e2 = torch.randn(2, 256, 32, 32)
    for mode in ("M2_coarse", "M3_multiscale"):
        m = ResidualAdapter(mode)
        y = m(e1, e2)
        assert torch.allclose(y, e2)
        loss = y.square().mean()
        loss.backward()
        assert (
            m.proj[-1].weight.grad is not None
            and float(m.proj[-1].weight.grad.abs().sum()) > 0
        )


def test_shape_and_frozen_input():
    e1 = torch.randn(1, 256, 64, 64)
    e2 = torch.randn(1, 256, 32, 32)
    m = ResidualAdapter("M3_multiscale")
    y = m(e1, e2)
    assert y.shape == e2.shape
    e1_native = torch.randn(1, 64, 64, 64)
    y_native = m(e1_native, e2)
    assert y_native.shape == e2.shape


def test_native_query_boundary_controls():
    base = object.__new__(SAM2Base)
    torch.nn.Module.__init__(base)
    base.query_adapter = None
    f1 = torch.randn(1024, 1, 256)
    f2 = torch.randn(256, 1, 256)
    native = base._apply_query_adapter([f1, f2], [(32, 32), (16, 16)])
    assert torch.equal(native[-1], f2)
    base.set_query_adapter(IdentityAdapter())
    identity = base._apply_query_adapter([f1, f2], [(32, 32), (16, 16)])
    assert torch.equal(identity[-1], f2)
    base.set_query_adapter(ResidualAdapter("M3_multiscale"))
    enriched = base._apply_query_adapter([f1, f2], [(32, 32), (16, 16)])
    assert enriched[-1].shape == f2.shape
    assert torch.equal(enriched[-1], f2)
