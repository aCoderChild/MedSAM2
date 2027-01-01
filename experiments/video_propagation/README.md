# Native video propagation

A probe can decode a structure even when the video predictor cannot track it. We therefore pass the adapted features through the native mask decoder, memory encoder and memory attention. Every learned branch starts as an identity residual and adds 33,601 trainable parameters to frozen MedSAM2.

## Historical identifiers

| Saved ID | Meaning | Residual branch input |
|---|---|---|
| M0_native | Original MedSAM2 | No adapter |
| M1_identity | No-op control | FPN2 unchanged |
| M2_coarse | Coarse-only residual adaptation | Native 256-channel FPN2 |
| M3_multiscale | Decoder-projected fine-to-coarse adaptation | 64-channel FPN1, aligned and repeated to 256 channels |
| M3a_pre | Original fine-to-coarse adaptation | Original 256-channel FPN1, spatially aligned |
| M4_white | Whitened coarse adaptation | Train-fitted whitening of FPN2 |
| N1 | Sequential propagation | ED, intermediate cine frames, ES |
| N2 | Endpoint-only propagation | ED and ES |
| I.5 / I.6 | Scale complementarity / feature geometry | Frozen endpoint probes |
| II | Temporal correspondence | Direct feature matching |
| III | Video propagation | Native predictor and interventions |

M4 applies a train-fitted centering and whitening transform before group normalization and projection. M3 repeats projected channels for dimensional alignment. Repetition cannot recover discarded information.

## Reproduction

From the root, with the private membership manifests, CAMUS data and historical worker snapshots installed, run the chronology audit in a separate output checkout. Build the seed 17 worker locally for private Kaggle use.

```bash
V=experiments/video_propagation
python "$V/audit_frame_timeline.py"
python "$V/package_adapter_grid_kaggle.py" 17
```

The independent trainer conditions each object on ED, detaches historical memory and supervises ES. The seed 17 worker fits whitening on training data and checks interrupted smoke recovery. Workers 29 and 41 mount that fit. The m2 worker covers coarse seed 41. Keep each worker's progress, final weights, training history, completion marker and provenance together.

The independent trainer uses training mode and three per-object backward passes. The historical batched pilot shares one evaluation-mode backbone pass across objects, trains the adapter and scales its mean loss by three. Both use the historical sequence slice. Their numerical equivalence has not been established. Keep the pilot separate.

Once all verified adapter inputs and private worker mounts exist, build the evaluation package. Run the second command only after downloading the full evaluation and setting EVALUATION_CSV to its evaluation.csv.

```bash
python "$V/package_adapter_grid_kaggle.py" eval
python "$V/analyze_adapter_grid.py" --full "$EVALUATION_CSV"
```

The analysis checks the frame manifest, all three seeds and the native versus identity control. Read the patient differences, intervals and temporal interactions under `outputs/native_propagation/phase_iii2/matched_three`. Positive target-minus-baseline Dice favors the target. Lower HD95 and false-positive rates are better. The no-argument analysis and initial grid reproduce historical results. Keep them separate.

The [pathway interventions](memory_pathways/) investigate how changes arise. The [audit](../../docs/RESEARCH_AUDIT.md) lists recovery constraints.
