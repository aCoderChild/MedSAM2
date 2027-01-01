# Dense frozen linear probe report

## Status

This report records the initial one-epoch dense-probe pass. It is complete for the patient-disjoint CAMUS development split and uses no held-out test patients. Phase I.4 convergence-controlled training is now implemented with a maximum of 30 epochs and patience 5 on validation foreground-only Macro Dice. The Kaggle notebook `linear_probe_kaggle.ipynb` is provided for the GPU run. The table below remains the initial baseline until that run completes.

## Protocol

- Checkpoint `checkpoints/MedSAM2_US_Heart.pt`, input 512 x 512.
- CAMUS manual ED and ES endpoint rows only. Derived/interpolated cine annotations are excluded.
- 400 training patients and 50 validation patients, with both available views retained.
- Pre-projection FPN levels 0, 1, and 2, each 256 channels. Native grids are 128 x 128, 64 x 64, and 32 x 32. Matched configurations use average pooling to 32 x 32.
- Each probe is a separate frozen-feature `Conv2d(256, 4, kernel_size=1)` trained with multiclass cross-entropy and no class weighting. Dense labels are downsampled with nearest-neighbor only for the feature-grid loss. Logits are bilinearly upsampled to 512 x 512, then nearest-resized to the original annotation resolution for scoring.
- Seeds are 17, 29, and 41. The initial baseline used one epoch, batch size 64, Adam, learning rate 0.001, and weight decay 0.0001. The convergence-controlled configuration uses a maximum of 30 epochs and patience 5.
- Surface metrics use the row and column physical spacing from CAMUS and a fixed 2 mm tolerance. Hard-background FPR is measured in the background band within 2 mm of the manual foreground boundary.
- `myocardium` is label 2 only. `lv_epi` is reported separately as the union of LV cavity and myocardium labels 1 and 2. It is not substituted for myocardium.

## Validation checks

- 1,800 manual endpoint frames were cached from the train and validation development cohort.
- The cache contains no test rows. Each row preserves patient, view, phase, frame index, original dimensions, and physical spacing.
- All probes use evaluation-mode frozen MedSAM2 feature extraction with gradients disabled. Only the probe parameters receive gradients.
- Discrete masks use nearest-neighbor interpolation. Predicted logits use bilinear interpolation.
- 21 checkpoints were trained and 4,200 validation frame records were evaluated. Results are aggregated over views and ED/ES frames within patient before the paired bootstrap.
- Qualitative figures were generated for eight validation examples and include image, manual mask, prediction, and foreground error.

## Results

Values below are patient-level means after averaging the three seed-specific patient results. The seed SD is shown in parentheses. These values are preliminary because the probes were trained for one epoch.

| Probe | LV cavity Dice | Myocardium Dice | LV epi Dice | LA Dice | Macro Dice | Macro NSD | Hard-background FPR |
|---|---:|---:|---:|---:|---:|---:|---:|
| FPN 0 native | 0.423 (0.017) | 0.369 (0.014) | 0.536 (0.002) | 0.204 (0.041) | 0.458 (0.009) | 0.226 (0.007) | 0.785 (0.003) |
| FPN 1 native | 0.495 (0.045) | 0.408 (0.013) | 0.600 (0.023) | 0.371 (0.013) | 0.532 (0.020) | 0.220 (0.006) | 0.821 (0.016) |
| FPN 2 native | 0.555 (0.010) | 0.486 (0.026) | 0.623 (0.018) | 0.344 (0.046) | 0.556 (0.008) | 0.249 (0.002) | 0.867 (0.007) |
| FPN 0 matched 32 | 0.448 (0.041) | 0.396 (0.041) | 0.566 (0.012) | 0.282 (0.073) | 0.493 (0.020) | 0.228 (0.012) | 0.741 (0.025) |
| FPN 1 matched 32 | 0.532 (0.036) | 0.451 (0.010) | 0.638 (0.025) | 0.397 (0.012) | 0.567 (0.017) | 0.251 (0.004) | 0.789 (0.027) |
| Coordinates matched 32 | 0.040 (0.059) | 0.049 (0.061) | 0.120 (0.078) | 0.003 (0.005) | 0.150 (0.026) | 0.088 (0.015) | 0.460 (0.262) |
| Intensity matched 32 | 0.103 (0.097) | 0.119 (0.206) | 0.459 (0.056) | 0.003 (0.006) | 0.255 (0.079) | 0.130 (0.059) | 0.777 (0.127) |

Boundary F1 and HD95 are present in `patient_metric_summary.csv`, and phase/view-specific values are in `patient_metric_by_phase_view.csv`. HD95 is undefined for empty predicted or reference classes and is excluded from finite summary statistics. Mean/median/IQR and frame-level diagnostic tables are also written by the finalizer.

The macro-Dice seed-averaged paired bootstrap for FPN 2 native minus FPN 1 native was +0.0241 with a 95% interval [0.0114, 0.0365]. FPN 2 native minus FPN 1 matched 32 was -0.0112 with interval [-0.0252, 0.0031]. These intervals are patient-level paired intervals, not token-level intervals.

## Audit of the earlier level-2 discriminability comparison

The earlier row labelled `mean_difference_b_minus_a` used the CSV column order. For `probe_a=fpn_level2_matched32` and `probe_b=fpn_level2_native`, the value was native minus matched, +0.005068, with interval [-0.001257, 0.011376]. The sign was therefore internally consistent. The interval crossed zero. The apparent inconsistency came from reading the subtraction direction without checking the probe columns.

## Interpretation and limits

The initial probe pass is consistent with useful anatomical information at all FPN levels, with level 2 strongest among native probes and level 1 strongest after matched-resolution pooling in macro Dice. The coordinate and intensity baselines show that spatial location and intensity explain part of the signal, but neither reaches the frozen FPN probe results. Hard-background FPR remains high, especially for the coarsest native probe, so foreground Dice alone overstates boundary reliability.

These are accessibility results from a linear decoder. They do not establish what the native MedSAM2 prompt/memory decoder uses, and they do not establish that a finer or coarser scale is intrinsically superior. One epoch is insufficient for a final ranking. The convergence-controlled run must replace this preliminary ranking before multiscale fusion. Class weighting, optimization schedule, boundary definitions, and tolerance are not tuned on the test cohort. Multiscale fusion and denser nonlinear probing remain intentionally deferred.

## Output files

- `outputs/representation/linear_probe/learning_curves.csv`
- `outputs/representation/linear_probe/patient_metric_summary.csv`
- `outputs/representation/linear_probe/patient_metric_by_phase_view.csv`
- `outputs/representation/linear_probe/paired_bootstrap_seed_averaged.csv`
- `outputs/representation/linear_probe/qualitative/*.png`
