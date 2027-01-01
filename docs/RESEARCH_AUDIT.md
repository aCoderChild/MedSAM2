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

## Final organization and disposition

```text
MedSAM2/
├── sam2/, efficient_track_anything/, training/    upstream and existing adapter integration
├── experiments/
│   ├── common/
│   │   ├── camus.py                 train/validation shards, endpoints, preprocessing, historical slice
│   │   ├── metrics.py               mask assembly, foreground and historical scores
│   │   ├── patient_statistics.py    matched views, seeds and paired inference
│   │   ├── feature_cache.py         frozen pyramid, decoder maps, manifest and array checks
│   │   └── run_state.py             atomic state, input fingerprints and completion
│   ├── representation/              readouts, controls and their JSON settings
│   ├── frame_matching/              direct label transfer
│   └── video_propagation/           adapters, chronology, evaluation and private workers
│       └── memory_pathways/         replay, interventions and analysis
├── tools/                           public snapshot utilities
├── tests/                           shared checks, packaging and archived results
└── docs/                            migration and audit
```

The [source map](RESEARCH_CODE_MAP.md) lists earlier renames. This pass keeps the existing descriptive entry points. Configurations stay with their consumers. Generated notebooks still invoke repository trainers. Distinct study dependencies and mounts justify separate builders. The initial results, plots, public snapshot and job recovery paths retain their own scripts.

- Merged representation/complementarity_cache.py into common/feature_cache.py. Removed the standalone complementarity_smoke.py from the index following its pre-existing working-tree deletion. Use the integrated smoke mode and fixtures for new checks. Use the baseline for the distinct historical SVD check.
- Consolidated at least seven duplicate paths. The pilot and token analysis now share image and mask preprocessing with the dense probe (four duplicate routines). Token analysis shares the endpoint loader and pyramid extraction (two more). The separate complementarity cache validator is gone. Native trainers and analyses also share the sequence slice, scores and patient utilities where compatible.
- Kept independent and batched trainers. Both use ED conditioning, historical memory and the ES Dice plus BCE objective with AdamW. The independent loop sums three gradients while logging the mean loss. The batched pilot multiplies its loss by three before scaled backward. Their model modes, shared encoding and mixed precision differ. Do not infer equivalence from identical parameter counts.

## Changes that can affect reproducibility

- **Checkpoint selection.** Complementarity and geometry now weight validation batch means by frame count. With 200 validation frames and batch size 64, the final eight frames previously carried one quarter of the weight. They now carry 4%. This can change early stopping and the chosen epoch. Use the legacy_batch option to reproduce the old weighting. Historical weights remain intact.
- **Metrics.** Added foreground_macro_dice alongside historical macro_dice. The new field excludes background and LV union. Distances use row and column spacing in mm. NSD pools surface matches within 2 mm. Boundary F1 uses directional precision and recall. HD95 takes the larger directional percentile. Two empty masks give perfect overlap and zero distance. One empty mask gives zero overlap and undefined HD95. Hard-background FPR scores background within 2 mm of foreground and is undefined for an empty band. Token-level ambiguity uses a separate grid neighborhood.
- **Statistics.** The complementarity analysis sorts patient IDs before sampling to make the fixed random seed reproducible. This may change historical Monte Carlo bounds. Native analysis retains 10,000 patient draws, seed 20261230, win/tie/loss tolerance 1e-6 and a 50-patient denominator. The temporal interaction contrasts the paired improvement under sequential and endpoint-only propagation.
- **Chronology.** The first-index training slice (legacy_first_index_v1) repeated ED in 383 of 400 training sequences and ES in 17. Historical sequential validation repeated ED in all 100. Endpoint pixels matched. The two audit CSVs regenerated in scratch matched byte for byte. The matched training series retains this slice. The unique_ed_es_v1 evaluator conditions on ED once and follows frame IDs toward ES in either index direction. Keep its tables separate. No retraining is needed for the shared historical slicing rule. A future change of training policy would require matched control and candidate retraining.
- **Cache and replay.** New caches record checkpoint, configuration, row order, dimensions, dtypes and input bytes. Local inputs without a revision use their content digest. Reject incomplete or mismatched caches. The legacy II.23 diagnostic reader pins the five files from the 1,800-frame archive. The new array checks validate headers and lengths but cannot detect every same-size value change. PCA output paths now match the actual NPZ files. Evaluation recovery checks code, model and inputs. Intervention hooks restore overwritten methods and adapters even when execution fails.
- **Recovery.** A checkpoint alone cannot complete a new run. Probes retain the best model as name_seed.pt and recover optimizer, random state and best snapshot from name_seed_last.pt. A matching .complete.json authenticates the file digests after the budget or early stop. Use --resume for interruptions or explicit reference budget extension. Adapters select the prescribed final step, with progress.pt for independent recovery and last.pt for batched recovery. The final last.pt and training_history.json must match complete.json. Smoke runs stay separate. The reference builder no longer imports an unrelated partial directory automatically. Use the original notebook for pre-migration partial runs. Never fabricate markers or merge different source fingerprints.

## Validation and limits

| Indicator | Baseline | Refactored |
|---|---:|---:|
| Experiment argparse entry points plus public tools | 20 + 4 | 20 + 4 |
| Research Python lines above 120 characters, including tests and tools | 365 | 69 |
| Ruff E701/E702 violations | 1,040 | 0 |
| Passing tests plus subtests in this workspace | 30 + 117 | 54 + 117 |
| Shared research modules in experiments/common | 0 | 5 |

Ruff formatting and unused import cleanup were scoped to research Python. Long embedded notebook strings and report text remain. The [reproduction guide](../experiments/README.md) gives the test commands. Private artifact checks skip when their fixtures are unavailable.

- The optional archived tests reproduce 600 corrected complementarity patient rows and 1,518 paired comparisons. Maximum absolute differences were 2.14e-14 or less. The two-seed historical adapter analysis exactly reproduced 900 patient rows, 126 paired contrasts, 252 view contrasts and 63 interactions.
- All 24 argparse help paths loaded. Thirteen private package variants and two pathway builds compiled without GPU submission. Package construction alone does not establish GPU readiness. Full evaluation still requires the verified private manifest and seven additional mounted adapter hashes.
- Scratch verification accepted 4,000 optimizer steps each for coarse seed 41, original-FPN seed 17 and whitened seed 17. First to last epoch mean training losses were 0.10586 to 0.06372, 0.12984 to 0.06999 and 0.17998 to 0.05359 respectively. These are training checks only. The two seed 17 weights matched fresh downloads byte for byte. The local seed 17 download lacks spectra.json and a verification marker. The independent verification used a full temporary download. No local job registry or historical results were updated.
- No new training, reserved-cohort access, GPU smoke execution or full matched-grid evaluation occurred. The five warnings come from the existing PyTorch attention context. Remaining workers beyond the two registered jobs were not confirmed. Numerical regression applies to the named analyses and fixtures only.
