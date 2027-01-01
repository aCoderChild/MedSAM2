"""Fetch a specific private run through the authenticated Kaggle CLI SDK and audit artifacts."""

import hashlib
import json
import sys
from pathlib import Path

import kaggle
import numpy as np
import pandas as pd
import requests
from kagglesdk.kernels.types.kernels_api_service import (
    ApiGetKernelRequest,
    ApiGetKernelSessionStatusRequest,
    ApiListKernelSessionOutputRequest,
)

version = sys.argv[1]
assert version.startswith("v") and version[1:].isdigit()
base = Path("outputs/representation/convergence")
out = base / version
out.mkdir(parents=True, exist_ok=True)


def request(cls):
    q = cls()
    q.user_name = "bunnoob2005"
    q.kernel_slug = "medsam2-camus-linear-probe"
    q.version_label = version
    return q


with kaggle.api.build_kaggle_client() as client:
    api = client.kernels.kernels_api_client
    status = api.get_kernel_session_status(
        request(ApiGetKernelSessionStatusRequest)
    ).status.name
    print(version, status)
    meta = api.get_kernel(request(ApiGetKernelRequest)).to_dict()["metadata"]
    assert meta["isPrivate"] and int(meta["currentVersionNumber"]) == int(version[1:])
    q = request(ApiListKernelSessionOutputRequest)
    while True:
        result = api.list_kernel_session_output(q)
        if result.log:
            (out / "run.log").write_text(result.log)
        for f in result.files:
            if "outputs/representation/convergence/" in f.file_name:
                data = requests.get(f.url, timeout=60)
                assert data.ok, data.status_code
                (out / Path(f.file_name).name).write_bytes(data.content)
        if not result.next_page_token:
            break
        q.page_token = result.next_page_token

assert status == "COMPLETE"
report = json.loads((out / "report.json").read_text())
print(report)
n = {"first": 1, "resume": 2, "reference": 30}[report["mode"]]
assert report["peak_reserved"] >= report["peak_allocated"] > 0
assert report["shapes"] == [[1, 256, g, g] for g in [128, 64, 32]]
assert (
    report["checkpoint"]
    == hashlib.sha256(Path("checkpoints/MedSAM2_US_Heart.pt").read_bytes()).hexdigest()
)
assert (
    report["encoder"]
    == "31523eda1590fb4007416e0c15092afc7e0f086d8c76eba7a33eaf80595abdc3"
)
for suffix, key in [("_last", "last_sha"), ("", "best_sha")]:
    assert (
        hashlib.sha256(
            (out / f"fpn_level2_native_seed17{suffix}.pt").read_bytes()
        ).hexdigest()
        == report[key]
    )
curves = pd.read_csv(out / "learning_curves.csv")
assert np.isfinite(curves.select_dtypes("number")).all().all()
assert list(curves.epoch) == list(range(1, report["last_epoch"] + 1))
assert curves.validation_foreground_macro_dice.argmax() + 1 == report["best_epoch"]
assert len(curves) == n or (n == 30 and len(curves) - report["best_epoch"] == 5)
if n == 2:
    old = base / sys.argv[2]
    assert report["prior"] == json.loads((old / "report.json").read_text())["last_sha"]
    pd.testing.assert_frame_equal(
        curves.head(1), pd.read_csv(old / "learning_curves.csv")
    )
frames = pd.read_csv(out / "frames.csv")
assert frames.groupby("split").patient_id.nunique().to_dict() == dict(
    train=400 if n == 30 else 5, validation=50 if n == 30 else 2
)
assert frames.groupby("patient_id").size().eq(4).all()
val = pd.read_csv(out / "validation.csv")
patients = pd.read_csv(out / "patients.csv").set_index("patient_id")
assert len(patients) == (50 if n == 30 else 2)
assert val.groupby("patient_id").size().eq(4).all()
for metric in ["dice", "nsd", "boundary_f1"]:
    columns = [x + "_" + metric for x in ["lv_cavity", "myocardium", "left_atrium"]]
    assert val[columns].apply(lambda c: c.between(0, 1)).all().all()
    np.testing.assert_allclose(val[columns].mean(axis=1), val["macro_" + metric])
pd.testing.assert_frame_equal(
    patients, val.groupby("patient_id")[patients.columns].mean()
)
assert val.hard_background_fpr.between(0, 1).all()
print("Verified", patients.mean().round(5).to_dict())
