# CAMUS dataset and baseline utilities

These utilities serve the independent public CAMUS reproduction, not the current adapter training pipeline. See [README_CAMUS.md](README_CAMUS.md) for commands and protocol limitations.

| File | Role |
|---|---|
| prepare_camus_public.py | Convert CAMUS parquet into videos, prompts, masks and index |
| evaluate_camus.py | Compute Dice/NSD for predictions |
| analyze_camus_failures.py | Inspect difficult videos and structures |
| compare_camus_patient_metrics.py | Compare two evaluator CSVs at patient level |

Do not substitute historical public-snapshot metrics for current foreground-only endpoint metrics without a protocol check.
