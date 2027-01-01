# Phase I.5 implementation plan

The primary checkpoint is `MedSAM2_latest.pt`. The smoke test is `complementarity_smoke.py`. It verifies manual-only rows, patient-disjoint smoke selection, runtime FPN dimensions, pooled 32x32 alignment, concatenation dimensions, train-only PCA input construction, finite tensors, and unchanged frozen encoder weights.

The complete implementation will use one pooled cache containing FPN0, FPN1, and FPN2 at 32x32. It will run unrestricted A1-A7 probes and capacity-controlled B1-B5 probes with seeds 17, 29, and 41. Caches and outputs are isolated under `outputs/representation/complementarity/`.
