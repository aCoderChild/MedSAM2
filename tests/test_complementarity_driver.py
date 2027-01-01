from experiments.representation.complementarity_driver import run_plan, train_run_count


def test_unique_run_plan():
    p = run_plan()
    assert len(p) == 33
    assert len(set(p)) == 33
    assert train_run_count() == 33
