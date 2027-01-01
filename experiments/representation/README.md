# Anatomical information in frozen features

A high-resolution map may preserve boundaries while a coarse map separates anatomical classes. Dense linear heads measure how much of this information a simple readout can use. Combining scales and comparing equal-dimensional PCA controls helps distinguish extra information from increased head capacity.

The [extraction pilot](FEATURE_EXTRACTION.md) captures Hiera, pre-projection FPN and decoder-facing maps. [Token classification](ANATOMICAL_DISCRIMINABILITY.md) examines anatomy and nearby background. These early studies used US Heart. The complementarity and geometry workers use Latest. Keep checkpoint comparisons separate.

Build the private packages from the repository root.

```bash
R=experiments/representation
python "$R/package_reference_probe_kaggle.py" first /tmp/medsam-reference
python "$R/package_complementarity.py"
python "$R/package_geometry_and_matching_kaggle.py"
```

Inside the configured Kaggle environment, these commands check the integrated probe and run the matrix in separate output directories.

```bash
python "$R/run_complementarity.py" --device cuda --smoke-test --output-root outputs/probe_run
python "$R/run_complementarity.py" --device cuda --resume --output-root outputs/probe_run
python "$R/analyze_complementarity.py" outputs/probe_run --bootstrap 10000
```

Inspect learning curves, per-frame scores, patient means and paired intervals. PCA is fitted on training tokens. B1 reuses A3 predictions. For historical checkpoint selection, pass `--validation-weighting legacy_batch` to the complementarity or geometry runner in a separate directory. A strong readout alone cannot establish that native memory uses the signal.

See the [dense probe guide](DENSE_LINEAR_PROBING.md), [complementarity plan](MULTISCALE_COMPLEMENTARITY_PLAN.md) and archived [extraction](FEATURE_EXTRACTION_REPORT.md), [discriminability](DISCRIMINABILITY_REPORT.md) and [probe](LINEAR_PROBE_REPORT.md) reports.
