# What the image encoder represents

These frozen experiments do not change pretrained MedSAM2.

| Study | Entry point | What it measures |
|---|---|---|
| Feature hierarchy | extract_frozen_features.py | Hiera, FPN and decoder-facing tensors; PCA maps |
| Anatomical discriminability | analyze_discriminability.py | Token classification, hard background, similarity |
| Dense linear probing | run_linear_probe.py | Anatomical segmentation accessible to linear heads |
| Scale complementarity | run_complementarity.py | Single and mixed scales with capacity controls |
| Feature geometry | run_feature_geometry_controls.py | PCA, whitening, rotation and channel shuffling |

Historical reports: [extraction](FEATURE_EXTRACTION_REPORT.md), [discriminability](DISCRIMINABILITY_REPORT.md), [dense probing](LINEAR_PROBE_REPORT.md), [complementarity plan](MULTISCALE_COMPLEMENTARITY_PLAN.md). See [extraction guide](FEATURE_EXTRACTION.md), [discriminability guide](ANATOMICAL_DISCRIMINABILITY.md), [linear-probe guide](DENSE_LINEAR_PROBING.md) for commands.

The complementarity cache, PCA, matrix and driver modules are shared infrastructure. Reference probe and Kaggle packagers retain original study settings. Early pilot/discriminability work used US Heart; later studies use Latest. Do not pool scores across checkpoints.
