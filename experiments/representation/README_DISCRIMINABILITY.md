# Anatomical feature discriminability

Run a five-patient smoke test first:

```bash
.venv_medsam/bin/python experiments/representation/analyze_discriminability.py \
  --config experiments/representation/discriminability_config.json --smoke
```

The smoke run uses the five development patients from the frozen extraction
pilot and verifies label coverage, mixed-token handling, native and matched
FPN grids, similarity computation, and deterministic sampling. It does not fit
validation classification because those five patients are development-only.

Run the patient-disjoint development analysis:

```bash
.venv_medsam/bin/python experiments/representation/analyze_discriminability.py \
  --config experiments/representation/discriminability_config.json
```

The full run uses all manually annotated ED/ES rows from CAMUS train and
validation splits. Train patients provide reference class prototypes. Validation
patients are evaluated once and are never used to fit reference prototypes or
select settings. Test patients are never loaded.

Configuration records the checkpoint, 512-resolution input, 32 by 32 matched
resolution, 0.80 purity threshold, 32-token-per-frame/class cap, random seed,
and 5-NN value. Outputs are written under `outputs/representation/` and are
ignored by Git.

The final class-wise results are in `classification_class_summary.csv`. The
`hard_background` rows report background recall only, since that subset contains
only background tokens by construction.
