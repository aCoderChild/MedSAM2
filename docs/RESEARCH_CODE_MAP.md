# Research code map and migration

The previous layout encoded research phase numbers in script names. This map preserves exact old-to-new paths. No original study is deleted. Historical output directories, configuration IDs and checkpoint keys remain stable.

## Which code is needed now?

- **Current:** [native video propagation](../experiments/video_propagation/README.md) and [memory pathway interventions](../experiments/video_propagation/memory_pathways/README.md).
- **Supporting evidence:** [representation](../experiments/representation/README.md) and [frame matching](../experiments/frame_matching/README.md); share frozen feature and metric utilities.
- **Historical but useful:** [public dataset reproduction](../tools/README.md), initial adapter and reference probe workflows. Keep for ablations and protocol provenance.
- **Foundation:** sam2/, efficient_track_anything/, and training/ are original/foundation-model infrastructure, not disposable experiment files. This refactor does not rewrite their implementations.

## Exact path migration

| Previous source path | New source path |
|---|---|
| experiments/native/adapters.py | [experiments/video_propagation/feature_adapters.py](../experiments/video_propagation/feature_adapters.py) |
| experiments/native/analyze_phase_iii1.py | [experiments/video_propagation/analyze_initial_adapter_results.py](../experiments/video_propagation/analyze_initial_adapter_results.py) |
| experiments/native/evaluate_phase_iii1.py | [experiments/video_propagation/evaluate_initial_adapter_grid.py](../experiments/video_propagation/evaluate_initial_adapter_grid.py) |
| experiments/native/package_phase32.py | [experiments/video_propagation/package_adapter_grid_kaggle.py](../experiments/video_propagation/package_adapter_grid_kaggle.py) |
| experiments/native/package_phase_iii1.py | [experiments/video_propagation/package_initial_adapter_kaggle.py](../experiments/video_propagation/package_initial_adapter_kaggle.py) |
| experiments/native/phase32_audit.py | [experiments/video_propagation/audit_training_checkpoints.py](../experiments/video_propagation/audit_training_checkpoints.py) |
| experiments/native/phase32_cached.py | [experiments/video_propagation/analyze_cached_feature_sources.py](../experiments/video_propagation/analyze_cached_feature_sources.py) |
| experiments/native/phase32_collect.py | [experiments/video_propagation/collect_adapter_job_results.py](../experiments/video_propagation/collect_adapter_job_results.py) |
| experiments/native/phase32_eval.py | [experiments/video_propagation/evaluate_unique_frame_grid.py](../experiments/video_propagation/evaluate_unique_frame_grid.py) |
| experiments/native/phase32_figures.py | [experiments/video_propagation/plot_adapter_grid_results.py](../experiments/video_propagation/plot_adapter_grid_results.py) |
| experiments/native/phase32_frames.py | [experiments/video_propagation/select_propagation_frames.py](../experiments/video_propagation/select_propagation_frames.py) |
| experiments/native/phase32_live.py | [experiments/video_propagation/stream_kaggle_progress.py](../experiments/video_propagation/stream_kaggle_progress.py) |
| experiments/native/phase32_monitor.py | [experiments/video_propagation/monitor_adapter_jobs.py](../experiments/video_propagation/monitor_adapter_jobs.py) |
| experiments/native/phase32_probe.py | [experiments/video_propagation/probe_feature_geometry.py](../experiments/video_propagation/probe_feature_geometry.py) |
| experiments/native/phase32_stats.py | [experiments/video_propagation/analyze_adapter_grid.py](../experiments/video_propagation/analyze_adapter_grid.py) |
| experiments/native/phase32_timeline.py | [experiments/video_propagation/audit_frame_timeline.py](../experiments/video_propagation/audit_frame_timeline.py) |
| experiments/native/phase32_worker.py | [experiments/video_propagation/adapter_grid_notebook_cell.py](../experiments/video_propagation/adapter_grid_notebook_cell.py) |
| experiments/native/phase33/analysis.py | [experiments/video_propagation/memory_pathways/analyze_pathway_interventions.py](../experiments/video_propagation/memory_pathways/analyze_pathway_interventions.py) |
| experiments/native/phase33/common.py | [experiments/video_propagation/memory_pathways/pathway_dependencies.py](../experiments/video_propagation/memory_pathways/pathway_dependencies.py) |
| experiments/native/phase33/content.py | [experiments/video_propagation/memory_pathways/probe_anatomical_content.py](../experiments/video_propagation/memory_pathways/probe_anatomical_content.py) |
| experiments/native/phase33/equivalence.py | [experiments/video_propagation/memory_pathways/check_whitening_equivalence.py](../experiments/video_propagation/memory_pathways/check_whitening_equivalence.py) |
| experiments/native/phase33/figures.py | [experiments/video_propagation/memory_pathways/plot_pathway_results.py](../experiments/video_propagation/memory_pathways/plot_pathway_results.py) |
| experiments/native/phase33/pathways.py | [experiments/video_propagation/memory_pathways/instrument_memory_pathways.py](../experiments/video_propagation/memory_pathways/instrument_memory_pathways.py) |
| experiments/native/phase33/publish.py | [experiments/video_propagation/memory_pathways/archive_pathway_results.py](../experiments/video_propagation/memory_pathways/archive_pathway_results.py) |
| experiments/native/phase33/queue_gpu.py | [experiments/video_propagation/memory_pathways/schedule_pathway_jobs.py](../experiments/video_propagation/memory_pathways/schedule_pathway_jobs.py) |
| experiments/native/phase33/quota.py | [experiments/video_propagation/memory_pathways/kaggle_quota.py](../experiments/video_propagation/memory_pathways/kaggle_quota.py) |
| experiments/native/phase33/recovery.py | [experiments/video_propagation/memory_pathways/evaluation_resume.py](../experiments/video_propagation/memory_pathways/evaluation_resume.py) |
| experiments/native/phase33/subgroups.py | [experiments/video_propagation/memory_pathways/analyze_anatomical_subgroups.py](../experiments/video_propagation/memory_pathways/analyze_anatomical_subgroups.py) |
| experiments/native/phase33/test_analysis.py | [experiments/video_propagation/memory_pathways/test_pathway_analysis.py](../experiments/video_propagation/memory_pathways/test_pathway_analysis.py) |
| experiments/native/phase33/test_runtime.py | [experiments/video_propagation/memory_pathways/test_pathway_runtime.py](../experiments/video_propagation/memory_pathways/test_pathway_runtime.py) |
| experiments/native/phase33/worker.py | [experiments/video_propagation/memory_pathways/evaluate_memory_interventions.py](../experiments/video_propagation/memory_pathways/evaluate_memory_interventions.py) |
| experiments/native/phase_iii1_batched.py | [experiments/video_propagation/train_batched_feature_adapters.py](../experiments/video_propagation/train_batched_feature_adapters.py) |
| experiments/native/phase_iii1_train.py | [experiments/video_propagation/train_feature_adapters.py](../experiments/video_propagation/train_feature_adapters.py) |
| experiments/native/run_native_sequential.py | [experiments/video_propagation/evaluate_sequential_propagation.py](../experiments/video_propagation/evaluate_sequential_propagation.py) |
| experiments/native/run_phase_iii0.py | [experiments/video_propagation/evaluate_endpoint_propagation.py](../experiments/video_propagation/evaluate_endpoint_propagation.py) |
| experiments/native/test_adapters.py | [experiments/video_propagation/test_feature_adapters.py](../experiments/video_propagation/test_feature_adapters.py) |
| experiments/native/test_batched.py | [experiments/video_propagation/test_batched_adapter_training.py](../experiments/video_propagation/test_batched_adapter_training.py) |
| experiments/native/test_phase32.py | [experiments/video_propagation/test_adapter_grid.py](../experiments/video_propagation/test_adapter_grid.py) |
| experiments/native/test_phase_iii1_analysis.py | [experiments/video_propagation/test_initial_adapter_analysis.py](../experiments/video_propagation/test_initial_adapter_analysis.py) |
| experiments/representation/COMPLEMENTARITY_PLAN.md | [experiments/representation/MULTISCALE_COMPLEMENTARITY_PLAN.md](../experiments/representation/MULTISCALE_COMPLEMENTARITY_PLAN.md) |
| experiments/representation/README.md | [experiments/representation/FEATURE_EXTRACTION.md](../experiments/representation/FEATURE_EXTRACTION.md) |
| experiments/representation/README_DISCRIMINABILITY.md | [experiments/representation/ANATOMICAL_DISCRIMINABILITY.md](../experiments/representation/ANATOMICAL_DISCRIMINABILITY.md) |
| experiments/representation/README_LINEAR_PROBE.md | [experiments/representation/DENSE_LINEAR_PROBING.md](../experiments/representation/DENSE_LINEAR_PROBING.md) |
| experiments/representation/TECHNICAL_REPORT.md | [experiments/representation/FEATURE_EXTRACTION_REPORT.md](../experiments/representation/FEATURE_EXTRACTION_REPORT.md) |
| experiments/representation/config.json | [experiments/representation/feature_extraction_config.json](../experiments/representation/feature_extraction_config.json) |
| experiments/representation/package_phase_i6_temporal.py | [experiments/representation/package_geometry_and_matching_kaggle.py](../experiments/representation/package_geometry_and_matching_kaggle.py) |
| experiments/representation/package_reference.py | [experiments/representation/package_reference_probe_kaggle.py](../experiments/representation/package_reference_probe_kaggle.py) |
| experiments/representation/phase_i5_stats.py | [experiments/representation/compare_capacity_controlled_probes.py](../experiments/representation/compare_capacity_controlled_probes.py) |
| experiments/representation/phase_i6_config.json | [experiments/representation/feature_geometry_config.json](../experiments/representation/feature_geometry_config.json) |
| experiments/representation/reference.py | [experiments/representation/train_reference_linear_probe.py](../experiments/representation/train_reference_linear_probe.py) |
| experiments/representation/run_phase_i6_controls.py | [experiments/representation/run_feature_geometry_controls.py](../experiments/representation/run_feature_geometry_controls.py) |
| experiments/representation/run_pilot.py | [experiments/representation/extract_frozen_features.py](../experiments/representation/extract_frozen_features.py) |
| experiments/representation/run_temporal_correspondence.py | [experiments/frame_matching/transfer_endpoint_masks.py](../experiments/frame_matching/transfer_endpoint_masks.py) |
| experiments/representation/verify_reference.py | [experiments/representation/verify_reference_probe_artifacts.py](../experiments/representation/verify_reference_probe_artifacts.py) |
| experiments/representation/write_phase_i6_ii_report.py | [experiments/representation/report_geometry_and_correspondence.py](../experiments/representation/report_geometry_and_correspondence.py) |
| experiments/temporal/analyze_phase_ii23.py | [experiments/frame_matching/analyze_feature_matching.py](../experiments/frame_matching/analyze_feature_matching.py) |
| experiments/temporal/package_phase_ii23.py | [experiments/frame_matching/package_feature_matching_kaggle.py](../experiments/frame_matching/package_feature_matching_kaggle.py) |
| experiments/temporal/run_joint_conditioning.py | [experiments/frame_matching/run_joint_conditioning.py](../experiments/frame_matching/run_joint_conditioning.py) |
| experiments/temporal/run_phase_ii2_ii3.py | [experiments/frame_matching/compare_feature_transforms.py](../experiments/frame_matching/compare_feature_transforms.py) |
| experiments/temporal/run_phase_ii4.py | [experiments/frame_matching/compare_joint_conditioning.py](../experiments/frame_matching/compare_joint_conditioning.py) |
| tools/paired_compare.py | [tools/compare_camus_patient_metrics.py](../tools/compare_camus_patient_metrics.py) |

## Before switching local or Kaggle jobs

Existing submitted notebooks embed their original source snapshot. Keep them on the old checkout until they finish. For new jobs, use descriptive paths; never merge partial evaluation files with a different source fingerprint. Use this map to update external launch scripts, Notion links and unpublished local scripts.

Private runtime artifacts are not included. Verify full unit tests and GPU smoke tests in the real environment before making this branch the working default.


## Audit findings and remaining validation

- The historical frame timeline audit intentionally reads old source member names from archived notebooks. It now accepts the new path for newly packaged notebooks, too.
- The evaluation recovery fingerprint includes source files. Renaming and updating imports changes it; partial evaluation cache reuse across this boundary must be rejected.
- The complementarity_cache.py helper has its own tests, but the main complementarity runner also implements cache loading/metadata independently. Consolidating those implementations would be a behavioral change and belongs in a separate tested change.
- The existing GPU pipeline depends on pinned data, checkpoints, locally generated membership/evaluation manifests and authenticated Kaggle access. Files in the public repository are not, by themselves, all runtime inputs. Do not remove those external artifacts.
- Verified in the refactor workspace: Python parsing/compile checks, four existing dependency-light tests, three layout tests, and construction/inspection of seven private source notebooks. These were package-generation tests only; no jobs were submitted. Full PyTorch/Hydra tests and actual GPU execution require the real environment.
