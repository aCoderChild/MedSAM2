"""One native L2 probe. Run from repository root via the private notebook."""

import io
import json
import platform
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from run_linear_probe import (
    build_cache,
    evaluate_probe,
    metrics,
    prepare_gt,
    rows_from_camus,
    sha256,
    train_probe,
    write_csv,
)

start = time.monotonic()
mode = sys.argv[1]
assert mode in ("first", "resume", "reference")
small = mode != "reference"
cfg = json.loads(Path(__file__).with_name("linear_probe_config.json").read_text())
out = Path(sys.argv[2])
ck = out / "checkpoints"
ck.mkdir(parents=True, exist_ok=True)
name = "fpn_level2_native"
cfg.update(
    level2_only=True,
    seeds=[17],
    epochs={"first": 1, "resume": 2, "reference": 30}[mode],
    device="cuda",
    output_root=str(out),
    patience=5,
    min_delta=0.0,
)
torch.cuda.reset_peak_memory_stats()
rows = rows_from_camus(cfg["dataset_root"])
patients = {
    s: sorted({r["patient_id"] for r in rows if r["split"] == s})
    for s in ("train", "validation")
}
assert list(map(len, patients.values())) == [400, 50]
assert set(patients["train"]).isdisjoint(patients["validation"])
assert (
    len(rows) == len({(r["patient_id"], r["phase"], r["view"]) for r in rows}) == 1800
)
assert all(
    r["view"] in ("2CH", "4CH") and 0 < min(r["spacing_x"], r["spacing_y"])
    for r in rows
)
if small:
    rows = [
        r
        for r in rows
        if r["patient_id"] in patients["train"][:5] + patients["validation"][:2]
    ]
assert len(rows) == (28 if small else 1800)
rows, cache = build_cache(cfg, Path("."), "cuda", rows)
info = json.loads((cache / "cache_metadata.json").read_text())
cfg["identity"] = sha256(cache / "cache_metadata.json")
assert info["n"] == len(rows)
write_csv(
    out / "frames.csv",
    [
        {
            k: r[k]
            for k in ("patient_id", "split", "view", "phase", "spacing_x", "spacing_y")
        }
        for r in rows
    ],
)
extract = time.monotonic()
last = ck / f"{name}_seed17_last.pt"
best = ck / f"{name}_seed17.pt"
resume = last.exists()
assert mode != "resume" or resume
prior = sha256(last) if resume else None
model, mean, std, hist, idx = train_probe(
    cfg, cache, rows, name, "fpn_level2", 32, 17, out, "cuda", resume
)
trained = time.monotonic()
b = torch.load(best, map_location="cpu", weights_only=False)
l = torch.load(last, map_location="cpu", weights_only=False)
assert l["epoch"] == len(hist) and (not small or len(hist) == cfg["epochs"])
assert all(
    torch.equal(t.cpu(), b["state_dict"][k]) for k, t in model.state_dict().items()
)
assert all(torch.isfinite(t).all() for t in l["state_dict"].values())
df = pd.DataFrame(hist)
assert np.isfinite(df.select_dtypes("number")).all().all()
assert b["best_epoch"] == 1 + df.validation_foreground_macro_dice.argmax()
fig, ax = plt.subplots(1, 2, figsize=(9, 3))
df.plot(x="epoch", y=["train_loss", "validation_loss"], ax=ax[0], title="Cross entropy")
df.plot(
    x="epoch",
    y="validation_foreground_macro_dice",
    ax=ax[1],
    legend=False,
    title="Foreground Dice on 32 × 32 grid",
)
fig.tight_layout()
fig.savefig(out / "curve.png")
gt = {
    int(i): prepare_gt(
        np.asarray(Image.open(io.BytesIO(rows[i]["mask"]["bytes"])).convert("L")),
        (rows[i]["spacing_y"], rows[i]["spacing_x"]),
    )
    for i in idx
}
records = evaluate_probe(
    model,
    mean,
    std,
    cache,
    rows,
    idx,
    name + "_seed17",
    "fpn_level2",
    32,
    out,
    "cuda",
    gt,
)
assert len(records) == (8 if small else 200)
for r in records:
    for key in ("dice", "nsd", "boundary_f1"):
        r["macro_" + key] = np.mean(
            [r[n + "_" + key] for n in ("lv_cavity", "myocardium", "left_atrium")]
        )
        assert 0 <= r["macro_" + key] <= 1
    assert 0 <= r["hard_background_fpr"] <= 1
write_csv(out / "validation.csv", records)
d = pd.DataFrame(records)
d.groupby("patient_id")[list(records[0])[8:]].mean().to_csv(out / "patients.csv")
test = np.zeros((32, 32), np.uint8)
test[4:8, 4:8] = 1
test[10:15, 10:15] = 2
test[20:24, 20:24] = 3
same = metrics(test, test, (1, 2))
assert same["macro_dice"] == same["macro_nsd"] == same["myocardium_boundary_f1"] == 1
assert same["hard_background_fpr"] == same["lv_epi_hd95"] == 0
shift = metrics(np.roll(test, 1, axis=1), test, (1, 2))
assert (
    shift["lv_cavity_hd95"] == 2
    and shift["lv_cavity_nsd"] == 1
    and shift["lv_cavity_dice"] == 0.75
)
assert metrics(np.roll(test, 2, axis=1), test, (1, 2))["lv_cavity_nsd"] < 1
torch.cuda.synchronize()
report = dict(
    mode=mode,
    config=cfg,
    python=platform.python_version(),
    torch=torch.__version__,
    cuda=torch.version.cuda,
    gpu=torch.cuda.get_device_name(),
    prior=prior,
    encoder=info["encoder_sha256"],
    checkpoint=info["checkpoint_sha256"],
    shapes=info["fpn_shapes"],
    peak_allocated=torch.cuda.max_memory_allocated(),
    peak_reserved=torch.cuda.max_memory_reserved(),
    cache_bytes=sum(p.stat().st_size for p in cache.iterdir()),
    seconds=time.monotonic() - start,
    extraction_setup=extract - start,
    training=trained - extract,
    best_epoch=b["best_epoch"],
    last_epoch=l["epoch"],
    last_sha=sha256(last),
    best_sha=sha256(best),
)
(out / "report.json").write_text(json.dumps(report, indent=2))
print(report)
