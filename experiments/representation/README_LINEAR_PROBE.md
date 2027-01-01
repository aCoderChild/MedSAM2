# Frozen dense linear probing

This experiment trains independent four-class `1x1` convolutional probes on frozen MedSAM2 pre-projection FPN features. The probe never calls prompts, memory attention, or the mask decoder.

## Reproduce

```bash
.venv_medsam/bin/python experiments/representation/run_linear_probe.py \
  --config experiments/representation/linear_probe_config.json --train-only
.venv_medsam/bin/python experiments/representation/run_linear_probe.py \
  --config experiments/representation/linear_probe_config.json --reuse-checkpoints
.venv_medsam/bin/python experiments/representation/finalize_linear_probe.py
```

The first command builds the frozen feature cache and trains all configured probes. The second evaluates saved checkpoints. The final command creates patient-level summaries, paired bootstrap intervals, phase/view tables, and qualitative figures. Caches, checkpoints, and results are under `outputs/representation/linear_probe/` and are ignored by Git.

The checked-in configuration is now the Phase I.4 convergence-controlled setting. It uses three seeds, a maximum of 30 epochs, and patience 5 on validation foreground-only Macro Dice. The one-epoch results remain documented as the initial baseline in `LINEAR_PROBE_REPORT.md`.

For a Kaggle GPU run, open `linear_probe_kaggle.ipynb`, attach the repository/data/checkpoint dataset, enable a GPU accelerator, and run the cells in order. The notebook reuses the cache and downloads the resulting `outputs/representation/linear_probe/` directory as an artifact.
