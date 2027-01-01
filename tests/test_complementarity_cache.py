import numpy as np
from pathlib import Path
from experiments.common.feature_cache import write_metadata, validate_cache


def test_cache_metadata_roundtrip(tmp_path):
    ck = tmp_path / "checkpoint.pt"
    ck.write_bytes(b"checkpoint")
    rows = [
        {
            "split": "train",
            "patient_id": "patient0001",
            "view": "2CH",
            "phase": "ED",
            "frame_index": 0,
        }
    ]
    shapes = {"fpn0": (1, 256, 32, 32), "labels512": (1, 512, 512)}
    meta = {
        "checkpoint": str(ck),
        "checkpoint_sha256": "x",
        "dataset_revision": "r",
        "precision": "float16",
        "rows": [["train", "patient0001", "2CH", "ED", 0]],
        "shapes": {k: list(v) for k, v in shapes.items()},
    }
    for n, s in shapes.items():
        np.lib.format.open_memmap(
            tmp_path / f"{n}.npy", mode="w+", dtype="float16", shape=s
        )
    write_metadata(tmp_path, meta)
    assert validate_cache(tmp_path, meta)


def test_invalid_cache_and_stale_input(tmp_path):
    from experiments.common.feature_cache import manifest

    ck = tmp_path / "model.pt"
    ck.write_bytes(b"checkpoint")
    cfg = dict(
        checkpoint=str(ck),
        sam2_config="configs/sam2.1_hiera_t512.yaml",
        dataset_revision="rev",
    )
    rows = [
        dict(
            split="train",
            patient_id="x",
            view="2CH",
            phase="ES",
            frame_index=1,
            image={"bytes": b"image"},
        )
    ]
    meta = manifest(cfg, rows, {"labels512": (1, 2, 2)})
    meta["encoder_sha256"] = "frozen"
    path = tmp_path / "labels512.npy"
    np.save(path, np.zeros((1, 2, 2), dtype="uint8"))
    assert not validate_cache(tmp_path, meta)
    write_metadata(tmp_path, meta)
    assert validate_cache(tmp_path, meta)
    rows[0]["image"]["bytes"] = b"different"
    assert not validate_cache(tmp_path, manifest(cfg, rows, {"labels512": (1, 2, 2)}))
    for shape, dtype in [((1, 4), "uint8"), ((1, 2, 2), "float16")]:
        np.save(path, np.zeros(shape, dtype=dtype))
        assert not validate_cache(tmp_path, meta)
    path.write_bytes(path.read_bytes()[:10])
    assert not validate_cache(tmp_path, meta)
