import torch
import pytest
import train_batched_feature_adapters as train


@pytest.mark.parametrize("mode", ["M2_coarse", "M3_multiscale"])
def test_native_batched(monkeypatch, mode, tmp_path):
    torch.manual_seed(17)
    torch.set_num_threads(2)
    model = train.build_sam2_video_predictor(
        "configs/sam2.1_hiera_t512.yaml",
        device="cpu",
        mode="eval",
        apply_postprocessing=False,
    ).requires_grad_(False)
    adapter = train.build_adapter(mode)
    model.set_query_adapter(adapter)
    calls = []

    def features(model, x):
        calls.append((x, torch.is_grad_enabled()))
        sizes = [(128, 128), (64, 64), (32, 32)]
        return (
            [torch.randn(h * h, 1, c) for (h, w), c in zip(sizes, [32, 64, 256])],
            [torch.zeros(h * h, 1, 256) for h, w in sizes],
            sizes,
        )

    def mask(row, c, device):
        y = torch.zeros(1, 1, 512, 512)
        y[:, :, 100:200, 100 * c : 100 * c + 60] = 1
        return y

    monkeypatch.setattr(train, "image_tensor", lambda row, d: row["frame_index"])
    monkeypatch.setattr(train, "frame_features", features)
    monkeypatch.setattr(train, "mask_tensor", mask)
    seq = [dict(frame_index=i) for i in range(3)]
    model.pred_obj_scores = False  # random weights may suppress all objects
    loss = train.sequence_loss(model, seq, seq[-1], seq[0], torch.device("cpu"), False)
    loss.backward()
    assert calls == [(2, False), (1, False), (0, True)]
    assert torch.isfinite(loss) and adapter.proj[-1].weight.grad.abs().sum() > 0
    path = tmp_path / "last.pt"
    train.save_progress(path, {"adapter": adapter.state_dict()})
    train.build_adapter(mode).load_state_dict(
        torch.load(path, weights_only=True)["adapter"]
    )
