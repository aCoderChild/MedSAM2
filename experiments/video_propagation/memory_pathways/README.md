# Where does adaptation affect propagation?

Changing a current query can improve one prediction. Writing a different memory can also change later predictions. The factorial controls P0–P3 turn these two changes on and off for the same trained weights. Fixed-history replay isolates a query change against a common history. Free-running predictions include feedback through later memory reads.

Use the verified [unique-frame grid](../README.md) and the corresponding private mounts. The scheduler builds workers from the same evaluation package. It can launch GPU jobs. The worker records attention summaries, anatomical readouts, pathway scores and per-mode completion manifests. Instance-local hooks restore prior methods and adapters on exit.

After verified worker retrieval, run from the repository root in a separate analysis checkout.

```bash
M=experiments/video_propagation/memory_pathways
python "$M/analyze_pathway_interventions.py" --full
python "$M/plot_pathway_results.py"
```

Read the patient-paired contrasts under `outputs/native_propagation/phase_iii3` alongside the structure and view summaries. Attention patterns alone cannot identify a mechanism. Compare replay with the free-running factorial contrasts. Cached token diagnostics and the whitening equivalence check require the original pooled archive.
