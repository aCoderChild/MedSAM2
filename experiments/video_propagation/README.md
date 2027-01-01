# Improving native video propagation

Main active research area. Unlike direct frame matching, this uses the actual native mask decoder, memory encoder and memory attention.

## Model definitions

IDs are stable checkpoint keys. Use descriptive names in research prose and figures.

| Saved ID | Meaning | Residual branch input |
|---|---|---|
| M0_native | Original MedSAM2 | No adapter |
| M1_identity | No-op control | FPN2 unchanged |
| M2_coarse | Coarse-only residual adaptation | Native 256-channel FPN2 |
| M3_multiscale | Decoder-projected fine-to-coarse adaptation | 64-channel FPN1, aligned and repeated to 256 channels |
| M3a_pre | Original fine-to-coarse adaptation | Original 256-channel FPN1, spatially aligned |
| M4_white | Whitened coarse adaptation | Train-fitted whitening of FPN2 |

Each learned adapter adds a residual to FPN2 while the original weights remain frozen. See feature_adapters.py. The initial M2/M3 comparisons are historical because the original sequential policy could repeat ED. Do not combine them with unique-frame results.

## Current workflow

1. **Audit training and chronology:** audit_training_checkpoints.py and audit_frame_timeline.py.
2. **Examine feature sources:** analyze_cached_feature_sources.py and probe_feature_geometry.py.
3. **Train adapters:** train_feature_adapters.py; package_adapter_grid_kaggle.py generates a private notebook using adapter_grid_notebook_cell.py.
4. **Collect verified results:** collect_adapter_job_results.py. monitor_adapter_jobs.py and stream_kaggle_progress.py orchestrate private jobs and retrieve artifacts.
5. **Evaluate complete grid:** evaluate_unique_frame_grid.py and select_propagation_frames.py. Analyze results with analyze_adapter_grid.py and plot_adapter_grid_results.py.
6. **Investigate mechanisms:** [memory_pathways/](memory_pathways/).

## Historical reproductions

- evaluate_endpoint_propagation.py and evaluate_sequential_propagation.py: original native baselines and historic adapter evaluation.
- evaluate_initial_adapter_grid.py and analyze_initial_adapter_results.py: original M0–M3 comparison.
- package_initial_adapter_kaggle.py and train_batched_feature_adapters.py: earlier training workflows.
- test_*.py: regression tests for adapters, training, chronology and statistics.

## Migration warning

Keep existing workers and local watchdogs on their original checkout until they finish. New packages use descriptive source paths but the same checkpoint/output identifiers. The recovery helper rejects partial evaluations with a different code signature; do not override it. Run regression tests and GPU smoke tests before switching the active workflow.
