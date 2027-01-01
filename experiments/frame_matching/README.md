# Direct correspondence between ED and ES

Transfer ED labels to ES using feature similarity. This isolates the effect of representation geometry before the native decoder and memory enter the pipeline. Compare single scales, joint features, rotation and whitening controls on the same validation patients.

Build a private package from the repository root with `python experiments/frame_matching/package_feature_matching_kaggle.py`. For an existing full pooled cache from the [complementarity study](../representation/), run in the configured worker environment.

```bash
python experiments/frame_matching/compare_feature_transforms.py \
  --cache outputs/probe_run/cache --output-root outputs/matching_run
```

Use the same cache and a fresh output root for `compare_joint_conditioning.py`. The cache must match the model, all manual rows and the preprocessing resolution. Compare per-structure Dice and near-boundary false positives in frame_metrics.csv. Aggregate by patient before comparing transforms. Matching accuracy measures label transfer and cannot establish native propagation quality.

The historical analysis in `analyze_feature_matching.py` expects the archived II.23 layout. Its macro_dice column uses the historical five-label convention.
