import pytest
import torch
import numpy as np
from experiments.representation.run_complementarity import train_one, validation_average


def test_short_batch_has_proportional_weight():
    assert validation_average([1, 0], [4, 1], "frame") == 0.8
    assert validation_average([1, 0], [4, 1], "legacy_batch") == 0.5


def test_interrupted_probe(tmp_path, monkeypatch):
    from experiments.representation import run_complementarity as probe

    torch.set_num_threads(1)
    rng = np.random.default_rng(8)
    rows = [
        dict(patient_id=str(i), split="train" if i < 3 else "validation")
        for i in range(6)
    ]
    x = rng.normal(size=(6, 2, 32, 32)).astype("float32")
    y = rng.integers(0, 4, (6, 32, 32))
    cfg = dict(lr=0.001, weight_decay=0.0001, batch_size=2, epochs=2, patience=3)

    def run(folder):
        cache = folder / "cache"
        cache.mkdir(parents=True, exist_ok=True)
        (cache / "metadata.json").write_text("fixture")
        return train_one("A", 17, x, y, rows, cfg, folder, "cpu", True)

    expected, hist = run(tmp_path / "control")
    save = probe.save_probe

    def interrupt(*args):
        save(*args)
        raise InterruptedError

    monkeypatch.setattr(probe, "save_probe", interrupt)
    with pytest.raises(InterruptedError):
        run(tmp_path)
    marker = tmp_path / "A/checkpoints/A_seed17_last.complete.json"
    assert not marker.exists()
    monkeypatch.setattr(probe, "save_probe", save)
    actual, resumed = run(tmp_path)
    assert marker.exists() and resumed == hist
    for k, v in expected["model"].items():
        torch.testing.assert_close(actual["model"][k], v, rtol=0, atol=0)
    monkeypatch.setattr(probe, "save_probe", interrupt)
    assert run(tmp_path)[1] == hist
    cfg["lr"] = 0.02
    with pytest.raises(ValueError):
        run(tmp_path)


def test_dense_budget_extension(tmp_path):
    from experiments.representation.run_linear_probe import train_probe

    rng = np.random.default_rng(33)
    ck = tmp_path / "checkpoints"
    ck.mkdir()
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "cache_metadata.json").write_text("small")
    np.save(cache / "features.npy", rng.normal(size=(4, 2, 4, 4)).astype("float16"))
    np.save(cache / "labels512.npy", rng.integers(0, 4, (4, 4, 4)))
    rows = [
        dict(patient_id=str(i), split="train" if i < 2 else "validation")
        for i in range(4)
    ]

    def run(epochs):
        cfg = dict(
            lr=0.001, weight_decay=0.0001, batch_size=2, epochs=epochs, patience=3
        )
        return train_probe(
            cfg, cache, rows, "dense", "features", 4, 17, tmp_path, "cpu", True
        )

    assert len(run(1)[3]) == 1
    assert len(run(2)[3]) == 2
    (ck / "dense_seed17.pt").write_bytes(b"broken")
    with pytest.raises(ValueError):
        run(2)
