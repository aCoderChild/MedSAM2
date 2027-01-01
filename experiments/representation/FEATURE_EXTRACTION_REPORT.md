# Frozen MedSAM2 multiscale representation pilot report

## Scope

The pilot uses `MedSAM2_US_Heart.pt` with
`sam2.1_hiera_t512.yaml`, 512 by 512 input preprocessing, and five training-split
CAMUS development patients (`patient0001` through `patient0005`). Both 2CH and
4CH views are included where available. Each selected sample is an `ed_es` row
with `gt_manual=True`, so the 20 extracted samples are manually annotated ED
and ES frames. No test or validation patient is used.

## Model trace

The config instantiates `SAM2Base` with `ImageEncoder(Hiera, FpnNeck)`.
Hiera uses four returned stages. At 512 input resolution, runtime tensors are:

| Location | Channels | Spatial size | Stride |
|---|---:|---:|---:|
| Hiera stage 1 | 96 | 128 x 128 | 4 |
| Hiera stage 2 | 192 | 64 x 64 | 8 |
| Hiera stage 3 | 384 | 32 x 32 | 16 |
| Hiera stage 4 | 768 | 16 x 16 | 32 |
| FPN level 0 before decoder projection | 256 | 128 x 128 | 4 |
| FPN level 1 before decoder projection | 256 | 64 x 64 | 8 |
| FPN level 2 before decoder projection | 256 | 32 x 32 | 16 |
| Decoder high-resolution `conv_s0` | 32 | 128 x 128 | 4 |
| Decoder high-resolution `conv_s1` | 64 | 64 x 64 | 8 |
| Decoder image embedding | 256 | 32 x 32 | 16 |

`ImageEncoder.scalp=1` removes the stride-32 FPN output from the model-facing
FPN list. The raw Hiera stride-32 output remains available for this study.
`FpnNeck` maps all stages to 256 channels and fuses selected levels in a
high-to-low-resolution top-down pass. The primary study space is the three
remaining pre-projection FPN levels.

`SAM2Base.forward_image` applies `sam_mask_decoder.conv_s0` and `conv_s1` to
FPN levels 0 and 1 when high-resolution decoder features are enabled. The
stride-16 FPN level is already the decoder image embedding. The video path then
selects the last three FPN levels, flattens each from BCHW to HWBC, and supplies
them to `_prepare_memory_conditioned_features`. Memory attention operates on
these flattened visual features together with temporal memory and object
pointer inputs. The pilot intentionally extracts visual representations before
memory conditioning because ED/ES single-frame extraction has no temporal
memory state.

## Extraction and validation

The standalone extractor calls the existing `build_sam2` constructor, sets
`eval()` and `requires_grad_(False)`, and runs under `torch.inference_mode()`.
It does not change native model code, architecture definitions, or checkpoint
weights. Masks are resized with nearest-neighbor interpolation. Images use the
same 512-square resize and ImageNet normalization convention as the existing
SAM2 frame loader.

All checks passed in `outputs/representation/camus_pilot/validation_checks.csv`:

- all feature values are finite
- feature dimensions agree with the recorded spatial stride
- repeated extraction has maximum absolute difference `0`
- the model state hash is unchanged before and after extraction
- every sample is a manual endpoint row
- every sample comes from the training development split

## PCA

PCA is fitted independently for each representation location. Within a
location, all pilot spatial vectors share one channel standardization and one
PCA basis. PCA maps use shared 1st-to-99th percentile display bounds across
pilot frames for that location. Colors must not be compared across locations.
The PCA explained variance and display ranges are in
`outputs/representation/camus_pilot/pca_manifest.csv`.

## Limitations

This pilot is descriptive. PCA maps do not establish that a feature encodes a
specific anatomical structure. The sample contains only five patients and does
not test temporal memory-conditioned features, probe linear separability, or
cross-patient generalization. No interpolated cine annotations were used.
Larger extraction should wait until this pilot and its alignment checks are
reviewed.
