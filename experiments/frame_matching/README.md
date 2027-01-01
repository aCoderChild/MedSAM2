# Matching anatomy between frames

These experiments directly transfer labels from ED to ES. They do not use native memory attention, memory encoder or decoder; their scores are not native video segmentation performance.

| Entry point | Purpose |
|---|---|
| transfer_endpoint_masks.py | Initial cosine nearest-token comparison of individual and combined FPN levels |
| compare_feature_transforms.py | Geometry transformations and weighted matching |
| run_joint_conditioning.py | Joint feature conditioning |
| compare_joint_conditioning.py | Capacity-controlled whitening and mixtures |
| analyze_feature_matching.py | Patient-level paired comparisons |
| package_feature_matching_kaggle.py | Generate private notebook for transformation matrix |

These supporting studies reuse representation caches and metrics. Historical outputs under outputs/temporal_correspondence/ retain their existing identities.
