# Research refactoring audit

Baseline 4d29d98fcd34cce0fae3a977b624dd2f17ab74bb on main. The checkout already had a deletion of complementarity_smoke.py. The Git tree at that revision preserves its original 28-frame SVD check. The runnable baseline passed 30 tests and 117 subtests. The baseline research, tool and test Python files contained 365 lines over 120 characters and 1,040 Ruff E701/E702 violations.

## Dependency and recovery inventory

- Upstream model, training, CT, RECIST, app, examples and notebooks remain separate. The existing SAM2 research integration passes a raw lateral map through the predictor and trainer and applies the optional query adapter in SAM2Base. Preserve those interfaces and the 512 configuration.
- Representation JSON and cached rows drive frozen probes. Frame matching reuses pooled endpoints, PCA and probe scores. Native training reads cine sequences. Its verification stage checks the training membership, checkpoint identity and whitening fit before private workers mount the results. The paired evaluation manifest then gates pathway analysis.
- Keep the six notebook generators. They differ in dependencies, weights, worker mounts, seed sets and recovery layout. Notebook cells, embedded member paths, CLI defaults and artifact consumers are dependencies even without Python imports. The source map records earlier renames.
- Retain historical reference probes, initial adapter comparisons, public CAMUS tools, timing and figure scripts. Independent training uses training mode, three encoder passes, detached history and summed gradients. The pilot batches objects with an evaluation-mode backbone, one encoder pass, separate autocast scopes and scaled gradients. Frozen weights alone do not establish equivalence.
- Preserve duplicate endpoints for the historical training comparison. Unique-frame evaluation uses half-sequence images and manual endpoint labels. Historical result directories remain local. Do not pool their scores with new chronological results.
- Problems found include two incomplete cache checks, validation averaged by batch, file presence interpreted as completion, and temporary hooks that could overwrite existing model state. Archived material cannot prove that a particular historical checkpoint would have changed.

## Job snapshot

Kaggle reported both registered workers (m2 and 17) complete. Only m2 had a local verified marker. No local monitor process was running. No new job, restart, remote edit or cancellation is part of this cleanup. Preserve old notebooks and their source digests for existing partial runs.
