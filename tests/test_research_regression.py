"""Numerical contracts that predate the shared research modules."""

import numpy as np
from experiments.representation.run_linear_probe import metrics, prepare_gt


def test_surface_conventions():
    truth = np.zeros((9, 9), dtype=np.uint8)
    truth[3, 3] = 1
    pred = np.roll(truth, 1, axis=0)
    scores = metrics(pred, truth, (3.0, 1.0), prepared=prepare_gt(truth, (3.0, 1.0)))
    assert scores["foreground_macro_dice"] == 2 / 3
    assert scores["lv_cavity_hd95"] == 3
    assert scores["lv_cavity_nsd"] == scores["lv_cavity_boundary_f1"] == 0
    assert scores["myocardium_dice"] == 1
    assert scores["myocardium_hd95"] == 0
    assert scores["hard_background_fpr"] == 0
    assert metrics(pred, truth, (2.0, 1.0))["lv_cavity_nsd"] == 1
    assert np.isnan(metrics(pred * 0, truth, (3.0, 1.0))["lv_epi_hd95"])


def test_split_and_timeline_guards(tmp_path):
    import pytest
    from experiments.common.camus import (
        read_split,
        split_indices,
        legacy_training_frames,
    )

    with pytest.raises(ValueError):
        read_split(tmp_path, "test")
    with pytest.raises(ValueError):
        split_indices([dict(patient_id="x", split=s) for s in ("train", "validation")])
    rows = [dict(frame_index=i) for i in (0, 0, 1, 2, 2)]
    assert [
        r["frame_index"] for r in legacy_training_frames(rows, rows[0], rows[-1])
    ] == [0, 0, 1, 2]
    assert [
        r["frame_index"] for r in legacy_training_frames(rows, rows[-1], rows[0])
    ] == [2, 1, 0, 0]


def test_patient_and_foreground_units():
    from experiments.common.metrics import foreground_macro_dice
    from experiments.common.patient_statistics import estimate
    import pandas as pd
    import pytest

    assert (
        foreground_macro_dice(
            dict(
                lv_cavity_dice=1,
                myocardium_dice=0,
                left_atrium_dice=0.5,
                lv_epi_dice=1,
                background_dice=1,
            )
        )
        == 0.5
    )
    with pytest.raises(ValueError):
        estimate(pd.Series([0.1, 0.4], index=["one", "one"]), "dice")
