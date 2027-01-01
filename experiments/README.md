# MedSAM2 research experiments on CAMUS

Start here rather than opening a phase-numbered script. Our research asks whether visual features already available in MedSAM2 can be used more effectively for medical video segmentation. The studies move from measuring anatomical information, to direct frame matching, to controlled interventions in the native video predictor.

| Question | Folder | Role |
|---|---|---|
| What anatomy is represented at each scale? | [representation/](representation/) | Frozen features, classification, dense probes, scale and geometry controls |
| Can features match anatomy across time? | [frame_matching/](frame_matching/) | ED-to-ES mask transfer without native memory or decoder |
| Can we improve real video segmentation? | [video_propagation/](video_propagation/) | Baselines, adapter training, controlled evaluation |
| Why does adaptation improve propagation? | [memory_pathways/](video_propagation/memory_pathways/) | Query versus memory-write interventions, attention reconstruction, fixed-history replay |
| How do we prepare and score the public dataset? | [tools/](../tools/) | Independent public CAMUS baseline |

The first two stages build evidence. The last two are the active research focus. Consult the [complete code map](../docs/RESEARCH_CODE_MAP.md) to locate every renamed file.

## Protocol
- Current backbone: pinned MedSAM2_latest.pt, 512×512.
- Existing training/validation/test patient membership is preserved. Do not consult the reserved test cohort during model selection.
- Native propagation: condition on manual ED and evaluate manual ES; the current evaluation uses unique chronological frame identities.
- Foreground macro Dice averages LV cavity, myocardium and left atrium only; report LV epicardial union separately.
- Training uses private Kaggle GPU notebooks. Packaging only builds notebooks; monitor/queue scripts can submit real jobs.
- Historical identifiers, output paths, revision pins and checkpoint keys remain unchanged. Do not resume code-fingerprinted partial evaluations across the rename.

Run from the repository root with the existing MedSAM2 environment. Do not commit medical data, model weights or generated outputs.
