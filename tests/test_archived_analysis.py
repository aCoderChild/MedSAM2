"""Optional regression checks on local, already-scored validation artifacts."""

from pathlib import Path
import shutil
import subprocess
import sys

import pandas as pd
import pytest

ROOT = Path("outputs")
PROBES = ROOT / "complementarity_results_only"
VIDEO = ROOT / "native_propagation"


def test_corrected_patient_tables(tmp_path):
    if not (PROBES / "paired_patient_bootstrap_corrected.csv").exists():
        pytest.skip("Archived complementarity results unavailable")
    shutil.copy(PROBES / "frame_metrics.csv", tmp_path)
    subprocess.run(
        [
            sys.executable,
            "experiments/representation/analyze_complementarity.py",
            str(tmp_path),
        ],
        check=True,
    )
    for name, keys in [
        ("patient_metrics", ["config", "patient_id"]),
        ("paired_patient_bootstrap", ["metric", "config_a", "config_b"]),
    ]:
        expected = pd.read_csv(PROBES / f"{name}_corrected.csv").set_index(keys)
        current = pd.read_csv(tmp_path / f"{name}.csv")
        if "value" in current:
            current = current.pivot(index=keys, columns="metric", values="value")
            current.columns.name = None
        else:
            current = current.set_index(keys)
        pd.testing.assert_frame_equal(
            current, expected, check_like=True, atol=1e-12, rtol=0
        )


def test_historical_grid_tables(tmp_path):
    src = VIDEO / "phase_iii1/analysis/frame_metrics.csv"
    archived = VIDEO / "phase_iii2"
    if not (src.exists() and (archived / "paired_bootstrap.csv").exists()):
        pytest.skip("Archived historical grid unavailable")
    from experiments.video_propagation.analyze_adapter_grid import analyze

    analyze(pd.read_csv(src), [17, 29], tmp_path)
    for name in (
        "paired_bootstrap",
        "patient_metrics",
        "temporal_interaction",
        "view_paired",
    ):
        pd.testing.assert_frame_equal(
            pd.read_csv(tmp_path / f"{name}.csv"),
            pd.read_csv(archived / f"{name}.csv"),
            check_exact=True,
        )
