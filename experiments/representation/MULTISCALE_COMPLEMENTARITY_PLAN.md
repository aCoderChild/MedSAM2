# Phase I.5 implementation plan

The primary checkpoint is `MedSAM2_latest.pt`. For an integrated smoke run use `run_complementarity.py --smoke-test` on Kaggle. The former standalone 28-frame SVD check is preserved at revision `4d29d98`.

The complete implementation will use one pooled cache containing FPN0, FPN1, and FPN2 at 32x32. It will run unrestricted A1-A7 probes and capacity-controlled B1-B5 probes with seeds 17, 29, and 41. Caches and outputs are isolated under `outputs/representation/complementarity/`.
