# CAMUS research guide

Start with [anatomical probes](representation/), then [direct correspondence](frame_matching/). The [native predictor](video_propagation/) tests whether accessible information helps segmentation over time. The [interventions](video_propagation/memory_pathways/) isolate the query and memory pathways.

## Setup

Run commands at the repository root in the upstream MedSAM2 environment. For local analysis and tests add the research dependencies.

```bash
python -m pip install pytest ruff pandas pyarrow scipy scikit-learn matplotlib
python -m pytest -q tests experiments/video_propagation
ruff check experiments tests tools --exclude '*.ipynb' --select E401,E701,E702,F401,F821,F841
```

Use licensed CAMUS parquet shards under `data/CAMUS/{ed_es,half_sequence}` and the matching model under `checkpoints/`. Private workers pin model and dataset revisions. Keep data, weights, credentials, outputs and generated notebooks outside Git. Builders write private notebooks under /tmp by default. Set MEDSAM_PACKAGE_DIR to an existing scratch directory to isolate builds. The reference probe accepts its destination as an argument. Inspect private inputs, license terms and quota before submission. The monitor and scheduler can submit real jobs.

## Data and comparisons

Training and validation use disjoint patients. The endpoint dataset provides manual end-diastolic (ED) and end-systolic (ES) annotations. Cine images supply intermediate context. Derived masks are excluded from manual targets. During propagation only ED supplies a prompt. ES is used for supervision or scoring after prediction. Keep the reserved test cohort closed.

The primary score averages LV cavity, myocardium and left atrium Dice. LV epicardial union combines cavity and myocardium. Report it separately. Historical macro_dice also includes background and union. Pair patients within the same protocol and model revision, averaging repeated views and matched seeds before inference. Never pool historical repeated-frame scores with unique-frame scores.

Use a fresh output root for new studies. See the [audit](../docs/RESEARCH_AUDIT.md) for historical recovery, metric conventions and validated comparisons, and the [source map](../docs/RESEARCH_CODE_MAP.md) for earlier paths.
