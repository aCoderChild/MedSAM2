# Frozen MedSAM2 anatomical discriminability report

## Design

This analysis uses `MedSAM2_US_Heart.pt` at 512 by 512 resolution. Only CAMUS
`ed_es` rows with `gt_manual=True` and phase ED or ES are included. The full
analysis contains 400 training patients and 50 validation patients, with both
views and both phases where present. The held-out test patients are excluded.

The primary representations are pre-projection FPN levels 0, 1, and 2. Native
analysis keeps each level's spatial grid. Matched analysis uses average pooling
to 32 by 32. Every token is L2-normalized. Tokens with label purity below 0.80
are excluded from the main analysis and counted as mixed in `coverage.csv`.
Each frame/class is capped at 32 randomly sampled tokens using seed 20261229.
The four mutually exclusive labels are background, LV cavity, myocardium, and
left atrium, using CAMUS values 0, 1, 2, and 3 respectively. Clean background
tokens adjacent to foreground on the token grid are flagged as hard background.

Classification references are patient-level class prototypes formed from
training-patient tokens. Validation predictions use either nearest class
centroid or 5-nearest-neighbor voting over training patient prototypes. Metric
summaries average per-patient results, so individual tokens are not treated as
independent statistical subjects. Paired bootstrap intervals compare the same
validation patients across representations.

## Observed validation results

The strongest observed all-token balanced accuracy is from FPN level 2. With
5-NN it is 0.821 for native features and 0.816 after 32 by 32 matching. FPN
level 1 reaches 0.685 native and 0.717 matched. FPN level 0 reaches 0.529
native and 0.675 matched. Coordinate and intensity baselines are approximately
0.42 to 0.46 depending on classifier and grid. The intensity baseline uses a
two-channel `[I, 1-I]` token representation before L2 normalization so that
normalization does not erase scalar intensity variation.

These values are descriptive evidence that the stride-16 FPN representation
contains more class-discriminative information under this protocol than the
finer FPN levels and the simple baselines. They do not establish that level 2
is universally superior, because this is a frozen linearized nearest-prototype
analysis on one cohort and one checkpoint.

Hard-background classification is substantially worse than all-token
classification. For example, FPN level 2 native nearest-centroid background
recall on hard-background subsets is about 0.31, while 5-NN is about 0.21. This identifies boundary
background as a major failure mode and should be considered in later probe
experiments.

## Similarity analysis

`similarity_patient.csv` contains patient-level intra-class cosine similarity,
inter-class cosine similarity, and cosine separation. The validation summaries
are in `similarity_summary.csv`, and class-by-class heatmaps are generated for
both train and validation patients. The matched-grid level-0, level-1, and
level-2 cosine separation scores are available for every class. The matrices
are descriptive and should not be interpreted as calibrated probabilities.

## Outputs

- `coverage.csv` records clean, mixed, sampled, purity, and hard-background counts.
- `classification_patient.csv` records validation-patient balanced accuracy and per-class recall.
- `classification_summary.csv` reports patient-level mean, median, and IQR.
- `classification_class_summary.csv` reports per-class validation recall summaries.
- `classification_paired_bootstrap.csv` reports paired patient-level bootstrap intervals.
- `similarity_patient.csv` and `similarity_summary.csv` contain cosine metrics.
- `similarity_*.png` contains train and validation similarity heatmaps.
- `analysis_metadata.json` records checkpoint hash, split, seed, purity threshold, and sampling cap.

## Limitations

The analysis does not use raw temporal memory-conditioned features. It studies
single-frame visual features before memory attention. It does not fit a trainable
segmentation probe, attention module, adapter, or aggregation module. The
coordinate and intensity baselines are intentionally simple and do not replace
anatomically controlled counterfactual tests. Mixed-label exclusion changes the
class composition at coarse scales, so coverage must be read with every metric.
PCA and UMAP, if added later, remain qualitative. No conclusion should be drawn
from token-level counts without the patient-level summaries.
