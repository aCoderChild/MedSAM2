# Frozen multiscale representation pilot

This pilot extracts frozen MedSAM2 representations from five development CAMUS
patients using only manually annotated ED and ES frames. It does not modify the
SAM2/MedSAM2 architecture, checkpoint, baseline evaluator, or model weights.

Run from the repository root with the environment that contains torch, Hydra,
pyarrow, scikit-learn, and matplotlib:

```bash
.venv_medsam/bin/python experiments/representation/extract_frozen_features.py \
  --config experiments/representation/feature_extraction_config.json
```

The primary configuration for current and future representation studies uses `MedSAM2_latest.pt`. Earlier pilot outputs using `MedSAM2_US_Heart.pt` are retained as historical preliminary observations. The default configuration uses `MedSAM2_latest.pt`,
`sam2.1_hiera_t512.yaml`, `patient0001` through `patient0005`, the CAMUS
training split, and ED/ES manual rows only. Add `--keep-features` to save
compressed feature maps. Feature caches and outputs are ignored by Git.

Representation locations are extracted separately:

- `raw_hiera` contains all four Hiera stage outputs.
- `pre_projection_fpn` contains the FPN outputs before decoder high-resolution
  projections. This is the primary representation space.
- `decoder_facing` contains `conv_s0(FPN level 0)`, `conv_s1(FPN level 1)`, and
  the top-level image embedding consumed by the decoder/memory path.

PCA is fit separately for every representation location over all pilot samples.
Features are channel-standardized using the shared pilot statistics before PCA.
PCA RGB display ranges are shared across frames within each location. Colors are
not comparable across different representation spaces or locations.

Outputs include `feature_manifest.csv`, `pca_manifest.csv`,
`validation_checks.csv`, `metadata.json`, PCA maps, and ED/ES visualizations.
The pilot must pass finite-value, alignment, determinism, unchanged-weight, and
manual-only checks before any larger extraction is attempted.
