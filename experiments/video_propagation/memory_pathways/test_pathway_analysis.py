from pathway_dependencies import DICE, FG
from analyze_pathway_interventions import factorial
import pandas as pd
import numpy as np
import pytest


def test_cells(tmp_path, monkeypatch):
    import analyze_pathway_interventions

    monkeypatch.setattr(analyze_pathway_interventions, "OUT", tmp_path)
    monkeypatch.setattr(analyze_pathway_interventions, "ROOT", tmp_path)
    (tmp_path / "configurations").mkdir()
    base = pd.DataFrame(
        [
            dict(
                patient_id=f"subject{i}",
                view=v,
                protocol="sequential",
                frame_policy="unique_ed_es_v1",
                frame_ids="0,1",
                frame_sha256=f"fixture{i}",
                n_frames=2,
            )
            for i in range(50)
            for v in ("2CH", "4CH")
        ]
    )
    base.to_csv(tmp_path / "configurations/evaluation_frames.csv", index=False)
    base["deformation"] = np.arange(100) / 100.0
    rows = []
    for s in (17, 29, 41):
        for h in ["anchor", "fixed", "free"]:
            for i, x in enumerate([0, 0.01, 0.02, 0.05]):
                d = base.assign(seed=s, scheme=h, cell=i)
                d[DICE] = 0.7 + d.deformation * 0.1 + x * (1 + d.deformation)
                d["hard_background_fpr"] = 1 - d[DICE]
                for c in FG + ["lv_epi"]:
                    for k in ["dice", "nsd", "boundary_f1"]:
                        d[c + "_" + k] = d[DICE]
                rows.append(d)
    d = pd.concat(rows, ignore_index=True)
    r, _ = factorial(d)
    a = r.query(
        "view=='both' and contrast=='interaction' and mode=='fixed' and metric==@DICE"
    ).iloc[0]
    assert a.mean_difference == pytest.approx(0.02 * 1.495) and a.n_patients == 50
    with pytest.raises(ValueError):
        factorial(d.iloc[1:])


def test_recovery(tmp_path):
    import evaluation_resume
    import torch
    import pytest

    model = torch.nn.Linear(2, 2)
    sig = evaluation_resume.fingerprint(model)
    file = tmp_path / "block.json"
    rows = [dict(patient_id="x", view="4CH", adapter_mode="M2", protocol="endpoint")]
    evaluation_resume.store(file, sig, rows, {})
    args = ([("x", "4CH")], "M2", "endpoint")
    assert evaluation_resume.load(file, sig, *args) == (rows, {})
    with torch.no_grad():
        model.bias.add_(1)
    with pytest.raises(ValueError):
        evaluation_resume.load(file, evaluation_resume.fingerprint(model), *args)


def test_quota_counts_days():
    from kaggle_quota import available
    from types import SimpleNamespace as NS
    from datetime import timedelta, datetime

    gpu = NS(
        total_time_allowed=timedelta(hours=45),
        time_used=timedelta(hours=48),
        time_reserved=timedelta(hours=10),
    )
    stats = NS(gpu_quota=gpu, quota_refresh_time=datetime(2027, 1, 2))
    client = NS(
        kernels=NS(
            kernels_api_client=NS(get_accelerator_quota_statistics=lambda: stats)
        )
    )
    assert available(client)[0] == -13 * 3600
