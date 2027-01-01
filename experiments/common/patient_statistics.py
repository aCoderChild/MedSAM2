"""Matched seeds and both views contribute one observation per patient."""

import numpy as np
from scipy.stats import ttest_1samp


def average_views(table):
    return (table.xs("2CH", level="view") + table.xs("4CH", level="view")) / 2


def average_seeds(groups, names):
    if not names or len(names) != len(set(names)):
        raise ValueError("Missing or duplicate seeds")
    return sum(groups[name] for name in names) / len(names)


def estimate(x, metric):
    if x.index.has_duplicates:
        raise ValueError("Duplicate patient units")
    x = x.dropna().to_numpy(float)
    n = len(x)
    if n < 2:
        raise ValueError("Insufficient complete pairs")
    rng = np.random.default_rng(20261230)
    boot = x[rng.integers(n, size=(10000, n))].mean(1)
    benefit = -x if metric.endswith(("hd95", "fpr")) else x
    sd = x.std(ddof=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return dict(
        metric=metric,
        n_patients=n,
        excluded=50 - n,
        mean_difference=x.mean(),
        ci95_low=lo,
        ci95_high=hi,
        dz=x.mean() / sd if sd > 0 else np.nan,
        win=(benefit > 1e-6).sum(),
        tie=(abs(x) <= 1e-6).sum(),
        loss=(benefit < -1e-6).sum(),
        p_two_sided=ttest_1samp(x, 0).pvalue if sd > 0 else float(x.mean() == 0),
    )
