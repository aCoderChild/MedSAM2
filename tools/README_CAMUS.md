# Public CAMUS reproduction

This workflow evaluates the released `MedSAM2_US_Heart.pt` checkpoint on the
`half_sequence` test split in `data/CAMUS`. It uses the first frame's ground
truth mask as the prompt, propagates through each of the 100 test videos, and
reports frame-wise and video-averaged Dice and NSD with a 2 mm tolerance.

```bash
python3 -m venv .venv_medsam --system-site-packages
.venv_medsam/bin/pip install hydra-core omegaconf iopath tqdm matplotlib opencv-python
.venv/bin/pip install pyarrow pillow numpy scipy

.venv/bin/python tools/prepare_camus_public.py
.venv_medsam/bin/python medsam2_infer_video.py \
  --sam2_cfg configs/sam2.1_hiera_t512.yaml \
  --sam2_checkpoint checkpoints/MedSAM2_US_Heart.pt \
  -i data/CAMUS_public_eval/videos \
  -m data/CAMUS_public_eval/prompts \
  -o data/CAMUS_public_eval/predictions \
  --use_all_masks
.venv_medsam/bin/python tools/evaluate_camus.py \
  --prediction-root data/CAMUS_public_eval/predictions \
  --ground-truth-root data/CAMUS_public_eval/masks \
  --output-csv data/CAMUS_public_eval/camus_results.csv
```

The downloaded CAMUS release is a newer parquet/NIfTI re-release, so these
numbers are a public-snapshot reproduction and should not be presented as an
exact rerun of the paper's original CAMUS input.

To compare the other public checkpoints, use the same command with separate
output directories and checkpoint paths, then run the evaluator for each:

```bash
.venv_medsam/bin/python medsam2_infer_video.py \
  --sam2_cfg configs/sam2.1_hiera_t512.yaml \
  --sam2_checkpoint checkpoints/MedSAM2_latest.pt \
  -i data/CAMUS_public_eval/videos -m data/CAMUS_public_eval/prompts \
  -o data/CAMUS_public_eval/predictions_latest \
  --use_all_masks

.venv_medsam/bin/python medsam2_infer_video.py \
  --sam2_cfg configs/sam2.1_hiera_t512.yaml \
  --sam2_checkpoint checkpoints/sam2.1_hiera_tiny.pt \
  -i data/CAMUS_public_eval/videos -m data/CAMUS_public_eval/prompts \
  -o data/CAMUS_public_eval/predictions_sam2_tiny \
  --use_all_masks
```

## Evaluation protocols

`prepare_camus_public.py` writes `index.csv` and deduplicates each
`patient_id/view/frame_index` key. When an endpoint and cine row collide, the
manual endpoint row is retained. `ed_index` and `es_index` come from the dataset
metadata. The prompt directory contains only the verified ED mask.

Run all three protocols against saved predictions:

```bash
python tools/evaluate_camus.py --prediction-root data/CAMUS_public_eval/predictions --protocol full --output-csv data/CAMUS_public_eval/us_heart_full.csv
python tools/evaluate_camus.py --prediction-root data/CAMUS_public_eval/predictions --protocol unprompted --output-csv data/CAMUS_public_eval/us_heart_unprompted.csv
python tools/evaluate_camus.py --prediction-root data/CAMUS_public_eval/predictions --protocol manual_endpoint --output-csv data/CAMUS_public_eval/us_heart_manual_endpoint.csv
```

`manual_endpoint` is the primary quantitative protocol. It scores only the
manually annotated ES endpoint after ED-to-ES propagation. `unprompted` is the
complementary cine protocol. It excludes the ED conditioning frame and scores
all remaining frames, including ES. `full` scores every unique frame. The
conditioning ED frame is excluded from both primary propagation protocols.

Each run reports frame-level mean and standard deviation, median, IQR, and
video mean. The CSV retains patient identifiers for paired patient-level
comparisons. Use `tools/compare_camus_patient_metrics.py A.csv B.csv` for a bootstrap 95%
confidence interval on paired patient-level metric differences.

The current inference outputs were corrected for the two views whose verified
ED frame is not frame zero. Only those two videos were rerun. ES masks were
never supplied as predictor inputs.

The 1024-resolution canonical SAM2.1-Tiny run is stored in
`predictions_sam2_tiny_1024`. The 512 run remains the resolution-matched baseline
for comparison with the 512 MedSAM2 checkpoints.

No repository documentation or checkpoint metadata establishes whether CAMUS
was present in foundation-model pretraining. Therefore these results should not
be called zero-shot generalization until that provenance is verified.

Per-patient failure analysis is generated with `tools/analyze_camus_failures.py`. Manual-endpoint results, rather than derived intermediate-frame results, should be used as the primary quantitative evidence. Small percentage-point differences should be interpreted with the paired patient-level confidence intervals.
