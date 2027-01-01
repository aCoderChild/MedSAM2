import pandas as pd
import pytest
from analyze_initial_adapter_results import analyze, METRICS, PRIMARY
from evaluate_initial_adapter_grid import MODES


def test_matched_patient_bootstrap(tmp_path):
    records = []
    for mode in MODES:
        for protocol in ["endpoint", "sequential"]:
            for i in range(50):
                for view in ["2CH", "4CH"]:
                    value = 0.2 + i * 0.001
                    if mode.startswith("M3"):
                        value += 0.1 if protocol == "endpoint" else 0.15
                        if mode.endswith("41"):
                            value += 0.3
                    records.append(
                        dict(
                            adapter_mode=mode,
                            protocol=protocol,
                            patient_id=i,
                            view=view,
                            **dict.fromkeys(METRICS, value),
                        )
                    )
    frame = pd.DataFrame(records)
    analyze(frame, tmp_path)
    paired = pd.read_csv(tmp_path / "paired_bootstrap.csv")
    assert paired.n_patients.eq(50).all()
    main = paired[
        (paired.metric == PRIMARY)
        & (paired.protocol == "endpoint")
        & (paired.target == "M3_multiscale")
        & (paired.baseline == "M2_coarse")
    ]
    assert main.mean_difference.item() == pytest.approx(0.1)
    interaction = pd.read_csv(tmp_path / "temporal_interaction.csv")
    for col in ("mean_difference", "ci95_low", "ci95_high"):
        assert interaction.loc[
            interaction.metric == PRIMARY, col
        ].item() == pytest.approx(0.05)
    with pytest.raises(ValueError, match="Missing"):
        analyze(frame.iloc[1:], tmp_path)
