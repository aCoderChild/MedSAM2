# Public CAMUS reproduction

The [public baseline guide](README_CAMUS.md) describes conversion, prompting, prediction scoring and case review for the historical public snapshot. It uses a separate cohort protocol. Keep it outside validation and method selection.

Inspect the scoring interface without loading data using `python tools/evaluate_camus.py --help`. Compare two evaluator CSVs with `compare_camus_patient_metrics.py` only when prompts, labels, patients and time points agree. The research workers and their package builders live with the [experiments](../experiments/README.md).
