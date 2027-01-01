import io
import numpy as np
from PIL import Image
from experiments.representation.run_complementarity import train_one, evaluate


def _row(patient, split):
    im = Image.fromarray(np.zeros((512, 512, 3), dtype=np.uint8))
    mask = np.zeros((512, 512), dtype=np.uint8)
    mask[160:350, 160:350] = 1
    b = io.BytesIO()
    im.save(b, format="PNG")
    mb = io.BytesIO()
    Image.fromarray(mask).save(mb, format="PNG")
    return {
        "patient_id": patient,
        "split": split,
        "view": "A2C",
        "phase": "ED",
        "spacing_x": 1.0,
        "spacing_y": 1.0,
        "image": {"bytes": b.getvalue()},
        "mask": {"bytes": mb.getvalue()},
    }


def test_training_checkpoint_and_resume(tmp_path):
    rows = [_row("p1", "train"), _row("p2", "train"), _row("p3", "validation")]
    rng = np.random.default_rng(4)
    feat = rng.normal(size=(3, 256, 32, 32)).astype("float16")
    labels = np.zeros((3, 512, 512), dtype=np.uint8)
    labels[:, 160:350, 160:350] = 1
    cfg = {
        "epochs": 1,
        "patience": 2,
        "batch_size": 2,
        "lr": 1e-3,
        "weight_decay": 0.0,
        "min_delta": 0.0,
    }
    payload, h = train_one(
        "A3_fpn2_native", 17, feat, labels, rows, cfg, tmp_path, "cpu", False
    )
    assert (tmp_path / "A3_fpn2_native/checkpoints/A3_fpn2_native_seed17.pt").exists()
    payload2, h2 = train_one(
        "A3_fpn2_native",
        17,
        feat,
        labels,
        rows,
        {**cfg, "epochs": 2},
        tmp_path,
        "cpu",
        True,
    )
    assert payload2["best_epoch"] >= 1
    result = evaluate(
        "A3_fpn2_native", 17, payload2, feat, labels, rows, np.array([2]), "cpu"
    )
    assert len(result) == 1 and np.isfinite(result[0]["lv_cavity_dice"])
