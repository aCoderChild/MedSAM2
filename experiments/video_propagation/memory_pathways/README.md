# Understanding why the adapter helps

This follows the unified adapter comparison. It distinguishes using changed current-frame features from writing changed historical information.

| File | Role |
|---|---|
| instrument_memory_pathways.py | Reconstruct attention and intercept query adaptation/memory writes |
| evaluate_memory_interventions.py | GPU worker for anchor, fixed-history and free-running interventions |
| pathway_dependencies.py | Load pinned model and verified adapters |
| probe_anatomical_content.py | Shared endpoint feature banks and anatomical probes |
| check_whitening_equivalence.py | Whitening/linear equivalence and normalization counterexample |
| analyze_pathway_interventions.py | Patient-paired factorial analysis |
| analyze_anatomical_subgroups.py | Structure, boundary and view comparisons |
| plot_pathway_results.py | Figures from measured outputs |
| archive_pathway_results.py | Provenance and results-only archive |
| schedule_pathway_jobs.py | Private Kaggle scheduling after verified unified evaluation |
| kaggle_quota.py | Correct remaining-time interpretation |
| evaluation_resume.py | Reject partial results with incompatible code/model signatures |

P0–P3 are intervention controls, not four trained models. They vary whether the current query and memory-write pathways are adapted. The exact definitions are in the worker and instrumentation modules. Validate before drawing mechanism conclusions.
