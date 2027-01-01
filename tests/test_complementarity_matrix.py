from experiments.representation.complementarity_matrix import (
    A_SPECS,
    B_SPECS,
    SEEDS,
    train_run_count,
)


def test_matrix_names_and_counts():
    assert len(A_SPECS) == 7
    assert len(B_SPECS) == 5
    assert len(SEEDS) == 3
    assert train_run_count() == 33


def test_primary_comparisons_exist():
    names = {s.name for s in A_SPECS}
    assert {
        "A3_fpn2_native",
        "A5_fpn0_fpn2",
        "A6_fpn1_fpn2",
        "A7_fpn0_fpn1_fpn2",
    } <= names
