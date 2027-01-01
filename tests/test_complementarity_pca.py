import numpy as np
from experiments.representation.complementarity_pca import fit_pca, transform


def test_pca_train_only_deterministic():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(8, 6, 4, 4)).astype("float32")
    p1 = fit_pca(x, np.arange(6), out_dim=3, seed=9, max_tokens=40)
    p2 = fit_pca(x, np.arange(6), out_dim=3, seed=9, max_tokens=40)
    assert p1["components"].shape == (3, 6)
    assert np.allclose(p1["components"], p2["components"])
    assert transform(x, p1).shape == (8, 3, 4, 4)
    assert np.isfinite(transform(x, p1)).all()
